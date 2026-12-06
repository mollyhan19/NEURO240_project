"""Train-selected head patching and unconditional train-mean ablation.

Run: python -m src.run_head_validation [--plot-only]
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import load_config
from .data import load_data
from .scoring import encode_prefix,load_model
from .patching import build_pairs
from .head_interventions import HeadEdit
from .run_followups import REVISION
from .plots import BLUE,ORANGE,GRAY,MUTED

OUT=Path('results/mechanism/head_validation')
SEEDS=range(5)


def selection(scores):
    """Only train scores select candidates; exploratory held-out ranks are preserved."""
    s=scores.copy();s['train_abs_gap']=s.gap_ref_train.abs()
    s=s.sort_values(['train_abs_gap','layer','head_index'],ascending=[False,True,True]).reset_index(drop=True)
    s['train_rank']=np.arange(1,len(s)+1)
    top=[(int(r.layer),int(r.head_index)) for r in s.head(6).itertuples()]
    sets=[(f'individual_L{L}H{h}',1,[(L,h)]) for L,h in top]
    sets += [(f'top_{k}',k,top[:k]) for k in range(2,7)]
    return s,sets


def random_heads(heads,seed,exclude,H=12):
    rng=np.random.default_rng(seed);out=[]
    for L in sorted({L for L,h in heads}):
        count=sum(l==L for l,h in heads)
        choices=[h for h in range(H) if (L,h) not in exclude]
        out += [(L,int(h)) for h in rng.choice(choices,count,replace=False)]
    return out


def batches(tok,prefixes,size,device):
    for start in range(0,len(prefixes),size):
        seq=[encode_prefix(tok,p) for p in prefixes[start:start+size]]
        ids=torch.full((len(seq),max(map(len,seq))),tok.eos_token_id,dtype=torch.long,device=device)
        mask=torch.zeros_like(ids)
        for j,row in enumerate(seq):ids[j,:len(row)]=torch.tensor(row,device=device);mask[j,:len(row)]=1
        yield start,ids,mask


@torch.no_grad()
def collect(model,tok,prefixes,size):
    dev=next(model.parameters()).device;stored={};hooks=[];zs=[];margins=[]
    words=['is','are','was','were','has','have'];w=[tok.encode(' '+x,add_special_tokens=False)[0] for x in words]
    for b,block in enumerate(model.gpt_neox.layers):
        hooks.append(block.attention.dense.register_forward_pre_hook(lambda m,a,b=b:stored.__setitem__(b,a[0])))
    try:
        for start,ids,mask in batches(tok,prefixes,size,dev):
            logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            rows=torch.arange(len(ids),device=dev);last=mask.sum(1)-1
            z=torch.stack([stored[b][rows,last].reshape(len(ids),12,64) for b in range(12)],dim=1)
            zs.append(z.float().cpu().numpy());margins.append(logits[rows,last][:,w].float().cpu().numpy())
    finally:
        for h in hooks:h.remove()
    return np.concatenate(zs),np.concatenate(margins)


@torch.no_grad()
def evaluate(model,tok,cases,cache,mean,heads,mode,batch_size):
    result=[];dev=next(model.parameters()).device
    with HeadEdit(model,heads,cache,mean,mode) as edit:
        for start,ids,mask in batches(tok,cases.recipient_prefix.tolist(),batch_size,dev):
            g=cases.iloc[start:start+len(ids)]
            edit.set_batch(ids,mask,g.donor_prefix_id.to_numpy())
            logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            x=logits[torch.arange(len(g),device=dev),mask.sum(1)-1].float()
            good=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in g.good_word],device=dev)
            bad=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in g.bad_word],device=dev)
            margin=(x.gather(1,good[:,None])-x.gather(1,bad[:,None])).squeeze(1).cpu().numpy()
            d=g.copy();d['logit_diff']=margin;d['edit_rss_l2']=edit.magnitude();result.append(d)
    return pd.concat(result,ignore_index=True)


def summarize(items):
    rows=[]
    group=['head_set','k','selection','seed','method','donor_type']
    for key,g in items.groupby(group):
        # Average same-number donors per recipient before estimating uncertainty.
        for structure,q in [('pp+rc',g),('pp',g[g.condition.eq('pp')]),('rc',g[g.condition.eq('rc')])]:
            for number,r in [(-1,q),(0,q[q.recipient_number.eq(0)]),(1,q[q.recipient_number.eq(1)])]:
                r=r.groupby(['recipient_id','recipient_lemma'],as_index=False).agg(
                    margin_loss=('margin_loss','mean'),correct=('correct','mean'),
                    flipped=('flip','mean'),eligible=('baseline_correct','first'),edit=('edit_rss_l2','mean'))
                lemmas=sorted(r.recipient_lemma.unique())
                vals=np.column_stack([r.margin_loss,r.correct,r.flipped,r.eligible.astype(float)])
                sums=np.stack([vals[r.recipient_lemma.eq(k)].sum(0) for k in lemmas]);n=np.array([r.recipient_lemma.eq(k).sum() for k in lemmas])
                ix=np.random.default_rng(0).integers(len(n),size=(2000,len(n)));b=sums[ix].sum(1)
                boot=np.column_stack([b[:,0]/n[ix].sum(1),b[:,1]/n[ix].sum(1),b[:,2]/b[:,3]])
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                row=dict(zip(group,key));row.update(structure=structure,recipient_number=number,n_recipients=len(r),
                    n_lemmas=len(lemmas),mean_edit_rss_l2=r.edit.mean())
                for j,(name,value) in enumerate([('margin_loss',r.margin_loss.mean()),('accuracy',r.correct.mean()),('flip_rate',r.flipped.sum()/r.eligible.sum())]):
                    row.update({name:value,name+'_lo':lo[j],name+'_hi':hi[j]})
                rows.append(row)
    return pd.DataFrame(rows)


def paired_diagnostics(items,out):
    """Paired controls and joint-minus-sum interaction, descriptive noun bootstrap."""
    top=items[items.selection.eq('train_top')]
    rows=[]
    def add(label,head_set,method,d):
        for structure,g in [('pp+rc',d),('pp',d[d.condition.eq('pp')]),('rc',d[d.condition.eq('rc')])]:
            agg=g.groupby('recipient_lemma').delta.agg(['sum','count']).to_numpy()
            ix=np.random.default_rng(0).integers(len(agg),size=(2000,len(agg)))
            b=agg[ix].sum(1);lo,hi=np.quantile(b[:,0]/b[:,1],[.025,.975])
            rows.append(dict(contrast=label,head_set=head_set,method=method,structure=structure,
                             n_recipients=len(g),estimate=g.delta.mean(),ci_low=lo,ci_high=hi))
    for (name,method),g in top.groupby(['head_set','method']):
        donor='opposite_number' if method=='patch' else 'train_mean'
        selected=g[g.donor_type.eq(donor)].set_index('recipient_id')
        random=items[items.head_set.eq(name)&items.method.eq(method)&items.selection.eq('random')&items.donor_type.eq(donor)].groupby('recipient_id').margin_loss.mean()
        d=selected.reset_index();d['delta']=d.margin_loss-d.recipient_id.map(random)
        add('selected_minus_random_seed_mean',name,method,d)
        if method=='patch':
            control=g[g.donor_type.eq('same_number')].groupby('recipient_id').margin_loss.mean()
            d['delta']=d.margin_loss-d.recipient_id.map(control)
            add('opposite_minus_same_number',name,method,d)
    ranking=pd.read_csv(out/'train_ranking.csv')['head'].head(6).tolist()
    for k in range(2,7):
        names=['individual_'+h for h in ranking[:k]]
        for method,donor in [('patch','opposite_number'),('mean','train_mean')]:
            joint=top[top.head_set.eq(f'top_{k}')&top.method.eq(method)&top.donor_type.eq(donor)].copy()
            singles=top[top.head_set.isin(names)&top.method.eq(method)&top.donor_type.eq(donor)].groupby('recipient_id').margin_loss.sum()
            joint['delta']=joint.margin_loss-joint.recipient_id.map(singles)
            add('joint_loss_minus_sum_individual_losses',f'top_{k}',method,joint)
    pd.DataFrame(rows).to_csv(out/'paired_contrasts.csv',index=False)


def plot(out):
    s=pd.read_csv(out/'summary.csv');s=s[s.structure.eq('pp+rc')&s.recipient_number.eq(-1)]
    top=s[s.head_set.str.startswith('top_')|s.head_set.eq('individual_L7H4')]
    fig,axes=plt.subplots(2,2,figsize=(9,6),constrained_layout=True)
    for i,(method,donor) in enumerate([('patch','opposite_number'),('mean','train_mean')]):
        d=top[top.method.eq(method)&top.donor_type.eq(donor)]
        for j,metric in enumerate(['margin_loss','flip_rate' if method=='patch' else 'accuracy']):
            ax=axes[i,j];g=d[d.selection.eq('train_top')].sort_values('k')
            ax.plot(g.k,g[metric],color=BLUE,marker='o',ms=3,label='train-selected heads');ax.fill_between(g.k,g[metric+'_lo'],g[metric+'_hi'],color=BLUE,alpha=.12)
            r=d[d.selection.eq('random')].groupby('k')[metric].agg(['mean','std'])
            ax.plot(r.index,r['mean'],color=GRAY,marker='o',ms=3,label='layer-matched random mean')
            ax.fill_between(r.index,r['mean']-r['std'],r['mean']+r['std'],color=GRAY,alpha=.18,label='random ±1 SD (5 seeds)')
            if method=='patch':
                ctrl=top[top.method.eq(method)&top.donor_type.eq('same_number')&top.selection.eq('train_top')].sort_values('k')
                ax.plot(ctrl.k,ctrl[metric],color=ORANGE,ls='--',label='same-number donors')
            ax.set_title(f'{"abcd"[2*i+j]}  {"Head-output patching" if i==0 else "Train-mean ablation"}')
            ax.set_xlabel('number of heads (k)');ax.set_xticks(range(1,7));ax.set_ylabel({'margin_loss':'margin loss (logits)','flip_rate':'flip rate | baseline correct','accuracy':'agreement accuracy'}[metric]);ax.axhline(0,color=MUTED,lw=.7)
            if j==1:ax.set_ylim(-.04,1.04)
    axes[0,0].legend(fontsize=6);axes[1,0].legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_head_causality.{ext}')
    plt.close(fig)
    names=pd.read_csv(out/'train_ranking.csv').head(6)['head'].tolist()
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),constrained_layout=True)
    for ax,method,donor in zip(axes,['patch','mean'],['opposite_number','train_mean']):
        for typ,color,offset in [('train_top',BLUE,-.13),('random',GRAY,.13)]:
            vals=[];lower=[];upper=[]
            for name in names:
                g=s[s.head_set.eq('individual_'+name)&s.method.eq(method)&s.donor_type.eq(donor)&s.selection.eq(typ)]
                value=g.margin_loss.mean();vals.append(value)
                lower.append(g.margin_loss.std(ddof=1) if typ=='random' else value-g.margin_loss_lo.iloc[0])
                upper.append(g.margin_loss.std(ddof=1) if typ=='random' else g.margin_loss_hi.iloc[0]-value)
            ax.bar(np.arange(6)+offset,vals,width=.26,color=color,label='selected' if typ=='train_top' else 'same-layer random',yerr=np.array([lower,upper]),error_kw=dict(lw=.7,capsize=2))
        ax.set_xticks(range(6),names,rotation=30);ax.set_ylabel('margin loss (logits)');ax.set_title(method);ax.axhline(0,color=MUTED,lw=.7);ax.legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_individual_heads.{ext}')
    plt.close(fig)


def run(out,size):
    from huggingface_hub import snapshot_download
    torch.manual_seed(0);torch.set_num_threads(4)
    if (out/'metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv('results/mechanism/heads/head_scores.csv');ranking,sets=selection(scores)
    ranking.to_csv(out/'train_ranking.csv',index=False)
    primary=set(sets[-1][2]);jobs=[]
    for name,k,heads in sets:
        jobs.append((name,k,'train_top',-1,heads))
        for seed in SEEDS:jobs.append((name,k,'random',seed,random_heads(heads,seed,primary)))
    pd.DataFrame([dict(head_set=a,k=b,selection=c,seed=d,heads=json.dumps(e)) for a,b,c,d,e in jobs]).to_csv(out/'head_sets.csv',index=False)
    cfg=load_config();tok,model=load_model(snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model']))
    model.set_attn_implementation('eager');data=load_data(cfg['data_dir'])
    pairs,cases,pool,excluded=build_pairs(tok,data)
    cases=cases[cases.condition.isin(['pp','rc'])].reset_index(drop=True)
    assert cases.recipient_id.nunique()==448
    pairs[pairs.condition.isin(['pp','rc'])].to_csv(out/'minimal_pairs.csv',index=False);cases.to_csv(out/'cases.csv',index=False)
    train=data[(data.source=='template')&data.split.eq('train')&data.condition.isin(['pp','rc'])]
    assert len(train)==927 and not set(train.subject_lemma)&set(cases.recipient_lemma)
    cache=Path(cfg['acts_dir'])/'pythia-160m'/'head_validation_float32';cache.mkdir(parents=True,exist_ok=True)
    fp=dict(revision=REVISION,prefixes=hashlib.sha256('\n'.join(pool.prefix).encode()).hexdigest(),train_ids=train.item_id.tolist())
    manifest=cache/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=fp:raise ValueError('Cache mismatch')
    manifest.write_text(json.dumps(fp,indent=2)+'\n')
    if (cache/'pool.npz').exists():
        saved=np.load(cache/'pool.npz');z=saved['z'];logits=saved['logits']
    else:
        z,logits=collect(model,tok,pool.prefix.tolist(),size);np.savez(cache/'pool.npz',z=z,logits=logits)
    if (cache/'train_mean.npy').exists():mean=np.load(cache/'train_mean.npy')
    else:
        tr,_=collect(model,tok,train.prefix.tolist(),size);mean=tr.astype(np.float64).mean(0).astype(np.float32);np.save(cache/'train_mean.npy',mean)
    np.savez_compressed(out/'train_means.npz',mean=mean,train_item_ids=train.item_id.to_numpy())
    word_index={w:i for i,w in enumerate(['is','are','was','were','has','have'])}
    cases['baseline_logit_diff']=[logits[r.recipient_prefix_id,word_index[r.good_word]]-logits[r.recipient_prefix_id,word_index[r.bad_word]] for r in cases.itertuples()]
    cases['baseline_correct']=cases.baseline_logit_diff.gt(0)
    recipients=cases.drop_duplicates('recipient_id').copy();base=recipients[['recipient_id','recipient_lemma','condition','recipient_number','baseline_logit_diff','baseline_correct']]
    base.to_csv(out/'baseline_scores.csv',index=False)
    old=pd.read_csv('results/mechanism/patching/baseline_scores.csv').set_index('recipient_id')
    olderr=float(np.max(np.abs(base.baseline_logit_diff.to_numpy()-old.loc[base.recipient_id].logit_diff.to_numpy())));assert olderr<.005
    check={}
    small=cases.iloc[:12].copy();small['donor_prefix_id']=small.recipient_prefix_id
    for mode in ['identity','patch']:
        q=evaluate(model,tok,small,z,mean,sets[-1][2],mode,size)
        err=float(np.max(np.abs(q.logit_diff-q.baseline_logit_diff)));assert err<.005;check[mode+'_max_abs']=err
    q=cases.iloc[:8];a=evaluate(model,tok,q,z,mean,[(7,4)],'patch',size);b=evaluate(model,tok,q,z,mean,[(7,4)],'patch',1)
    err=float(np.max(np.abs(a.logit_diff-b.logit_diff)));assert err<.005;check['batching_max_abs']=err
    # Hooks must have been removed, and final-block edits are linear through unchanged W_O.
    assert all(not block.attention.dense._forward_pre_hooks for block in model.gpt_neox.layers)
    if (out/'item_scores.csv').exists():
        items=pd.read_csv(out/'item_scores.csv')
        expected={(name,typ,seed) for name,k,typ,seed,heads in jobs}
        assert set(map(tuple,items[['head_set','selection','seed']].drop_duplicates().to_numpy()))==expected
        assert items.recipient_id.nunique()==448 and len(items)==len(jobs)*(len(cases)+len(recipients))
        expected_base=recipients.set_index('recipient_id').baseline_logit_diff
        assert np.max(np.abs(items.baseline_logit_diff-items.recipient_id.map(expected_base)))<1e-6
        print('Reusing complete per-item scores; repeating validation only',flush=True)
    else:
        allitems=[]
        for name,k,typ,seed,heads in jobs:
            parts=[]
            for method,g in [('patch',cases),('mean',recipients)]:
                d=evaluate(model,tok,g,z,mean,heads,method,size)
                if method=='mean':d['donor_type']='train_mean';d['donor_number']=-1;d['donor_lemma']=''
                d=d.assign(head_set=name,k=k,selection=typ,seed=seed,method=method,
                           correct=d.logit_diff.gt(0),margin_loss=d.baseline_logit_diff-d.logit_diff)
                d['flip']=d.baseline_correct&~d.correct
                parts.append(d)
            joined=pd.concat(parts,ignore_index=True);allitems.append(joined)
            print(f'{name} {typ} seed={seed} complete',flush=True)
        items=pd.concat(allitems,ignore_index=True)
    keep=['case_id','pair_id','recipient_id','condition','recipient_lemma','recipient_number',
          'donor_lemma','donor_number','donor_type','control_index','direction','congruent',
          'baseline_logit_diff','baseline_correct','logit_diff','correct','margin_loss','flip',
          'edit_rss_l2','head_set','k','selection','seed','method']
    items=items[keep];items.to_csv(out/'item_scores.csv',index=False)
    summary=summarize(items);summary.to_csv(out/'summary.csv',index=False);paired_diagnostics(items,out)
    paths=[Path('src/run_head_validation.py'),Path('src/head_interventions.py'),Path('src/patching.py'),Path('results/mechanism/heads/head_scores.csv'),Path('data/agreement_template.jsonl')]
    metadata=dict(model=cfg['model'],revision=REVISION,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device=str(next(model.parameters()).device),dtype=str(next(model.parameters()).dtype),train_n=len(train),n_recipients=len(recipients),
        primary_top6=[f'L{L}H{h}' for L,h in sets[-1][2]],selection='abs(gap_ref_train), fixed top 6; no test behavior used',
        random_seeds=list(SEEDS),random_policy='same layer counts, without replacement; exclude all primary top6',n_boot=2000,bootstrap_seed=0,
        old_baseline_max_abs=olderr,validation=check,coordinates='pre-W_O head-major z chunk, L=block index+1, zero-based head',
        mean='unconditional average over 927 original PP/RC training last-token head outputs, float64 accumulation',
        patch='clean donor cache at every targeted layer, without patching donor trajectory',
        edit_magnitude='root sum of squared per-layer residual-space edit L2 norms, not a combined-vector norm',
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        versions={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','matplotlib']})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n');plot(out);print('Finished',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    if a.plot_only:plot(a.output)
    else:run(a.output,a.batch_size)
