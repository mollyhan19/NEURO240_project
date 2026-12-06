"""L7H4 source interventions and temporally valid LEACE-conditioned head ablation.

Run: python -m src.run_source_recovery [--plot-only]
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import load_config
from .data import load_data
from .scoring import load_model
from .interventions import AffineEdit,intervene
from .run_followups import AttentionKnockout,token_spans,REVISION
from .run_recovery_attention import collect
from .run_all_tokens import linear_probe
from .run_heads import SOURCES,gap
from .mechanisms import recovery_mask,cluster_interval
from .token_roles import align_tokens
from .head_interventions import HeadEdit
from .run_head_validation import random_heads
from .source_heads import HeadSourceKnockout,source_keys
from .plots import BLUE,ORANGE,AQUA,GRAY,MUTED

OUT=Path('results/mechanism/source_recovery')
TARGETS=['none','subject','intermediate','attractor','opening_determiner','self']
LATE=[(8,1),(10,3),(12,7),(12,11)]


class MeanBatch:
    """Adapter for the existing collector's per-batch mask/position callback."""
    def __init__(self,edit,attention=None):self.edit=edit;self.attention=attention
    def set_batch(self,spans,T,device):
        mask=torch.zeros(len(spans),T,dtype=torch.long,device=device)
        for i,s in enumerate(spans):mask[i,:s['last']+1]=1
        self.edit.set_batch(None,mask,np.zeros(len(spans),int))
        if self.attention is not None:self.attention.set_batch(spans,T,device)


def behavior_summary(items,group):
    rows=[]
    for key,g in items.groupby(group,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        for structure,q in [('pp+rc',g),('pp',g[g.condition.eq('pp')]),('rc',g[g.condition.eq('rc')])]:
            q=q.copy();q['margin_loss']=q.baseline_logit_diff-q.logit_diff
            rows.append(dict(zip(group,key))|dict(structure=structure,n=len(q),accuracy=q.correct.mean(),
                mean_margin=q.logit_diff.mean(),margin_loss=q.margin_loss.mean(),**cluster_interval(q,'margin_loss')))
    return pd.DataFrame(rows)


def source_contributions(df,out):
    z=dict(np.load('results/mechanism/heads/head_items.npz'))
    labels=df.set_index('item_id').loc[z['item_id']]
    rows=[]
    for i,item in enumerate(labels.itertuples()):
        for j,role in enumerate(SOURCES):
            rows.append(dict(item_id=item.Index,subject_lemma=item.subject_lemma,subject_number=item.subject_number,
                split=item.split,condition=item.condition,source=role,projection=z['src'][i,6,4,j],attention=z['attn'][i,6,4,j]))
    d=pd.DataFrame(rows);d.to_csv(out/'source_contribution_items.csv',index=False)
    summary=[]
    for split in ['train','test']:
        for structure in ['pp+rc','pp','rc']:
            x=d[d.split.eq(split)]
            if structure!='pp+rc':x=x[x.condition.eq(structure)]
            for role,q in x.groupby('source'):
                summary.append(dict(split=split,structure=structure,source=role,
                    number_gap=q[q.subject_number.eq(1)].projection.mean()-q[q.subject_number.eq(0)].projection.mean(),
                    mean_attention=q.attention.mean(),n=q.item_id.nunique()))
    pd.DataFrame(summary).to_csv(out/'source_contribution_summary.csv',index=False)
    grouped=[]
    for (item_id,split,condition,number,lemma),g in d.groupby(['item_id','split','condition','subject_number','subject_lemma']):
        g=g.set_index('source')
        mapping={'subject':['subject'],'intermediate':['prep','relative_marker'],
                 'attractor_span':['attractor']+(['self'] if condition=='pp' else []),
                 'opening_determiner':['subject_det'],'self':['self']}
        for target,roles in mapping.items():
            grouped.append(dict(item_id=item_id,split=split,condition=condition,subject_number=number,
                subject_lemma=lemma,source=target,projection=g.loc[roles,'projection'].sum(),attention=g.loc[roles,'attention'].sum()))
    grouped=pd.DataFrame(grouped);grouped.to_csv(out/'source_group_items.csv',index=False)
    group_summary=[]
    for (split,role),q in grouped.groupby(['split','source']):
        for structure,x in [('pp+rc',q),('pp',q[q.condition.eq('pp')]),('rc',q[q.condition.eq('rc')])]:
            cells=x.groupby(['subject_lemma','subject_number']).projection.mean().unstack()
            gaps=(cells[1]-cells[0]).to_numpy()
            ix=np.random.default_rng(0).integers(len(gaps),size=(2000,len(gaps)))
            lo,hi=np.quantile(gaps[ix].mean(1),[.025,.975])
            group_summary.append(dict(split=split,source=role,structure=structure,number_gap=gaps.mean(),
                gap_lo=lo,gap_hi=hi,mean_attention=x.attention.mean(),n=x.item_id.nunique()))
    pd.DataFrame(group_summary).to_csv(out/'source_group_summary.csv',index=False)
    err=float(np.max(np.abs(z['src'][:,6,4].sum(-1)-z['proj_ref'][:,6,4])))
    assert err<1e-5
    return err


def validate_attention_scope(model,tok,df,spans,records):
    small=df.iloc[:8];sp=spans[:8];rr=records[:8];checks={}
    clean=[]
    with HeadSourceKnockout(model,'none',record=clean) as ko:
        collect(model,tok,small,rr,ko,[7],8)
    for target in TARGETS[1:]:
        edited=[]
        with HeadSourceKnockout(model,target,record=edited) as ko:
            batch,_=collect(model,tok,small,rr,ko,[7],8)
        # Only head 4's last-query row may differ from the clean attention tensor.
        allowed=torch.ones_like(clean[0],dtype=torch.bool)
        for j,r in enumerate(rr):allowed[j,4,r['last'],:]=False
        err=float((clean[0]-edited[0]).abs()[allowed].max())
        assert err<2e-6
        checks[target+'_non_target_attention_max_abs']=err
        if target=='subject':
            with HeadSourceKnockout(model,target) as ko:
                single,_=collect(model,tok,small,rr,ko,[7],1)
            err=float(np.max(np.abs(batch.logit_diff-single.logit_diff)));assert err<.005
            checks['source_batching_max_abs']=err
    rec={}
    with AttentionKnockout(model,layers=range(8,13),blocked=recovery_mask('all_prior'),record=rec) as ko:
        collect(model,tok,small,sp,ko,[12],8)
    err=max(float(w[j,:,r['last'],:r['last']].abs().max()) for L,ws in rec.items() if L>=8 for w in ws for j,r in enumerate(sp))
    assert err==0;checks['all_prior_blocked_weight_max_abs']=err
    return checks


def plot(out):
    src=pd.read_csv(out/'source_group_summary.csv');s=pd.read_csv(out/'source_summary.csv')
    roles=['subject','intermediate','attractor_span','opening_determiner','self']
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    g=src[src.split.eq('test')&src.structure.eq('pp+rc')].set_index('source').loc[roles]
    axes[0].bar(range(len(g)),g.number_gap,color=BLUE,yerr=np.stack([g.number_gap-g.gap_lo,g.gap_hi-g.number_gap]),error_kw=dict(lw=.7,capsize=2));axes[0].set_xticks(range(len(g)),['subject','intermediate','attractor (full span)','opening determiner','self'],rotation=30,ha='right')
    axes[0].set_title('a  L7H4 clean source contributions');axes[0].set_ylabel('plural − singular number projection');axes[0].axhline(0,color=MUTED,lw=.7)
    g=s[s.structure.eq('pp+rc')&~s.source.eq('none')].set_index('source').loc[['subject','intermediate','attractor','opening_determiner','self']].reset_index()
    axes[1].bar(range(len(g)),g.margin_loss,color=ORANGE,
        yerr=np.stack([g.margin_loss-g.ci_low,g.ci_high-g.margin_loss]),error_kw=dict(lw=.7,capsize=2))
    axes[1].set_xticks(range(len(g)),['subject','intermediate','attractor (full span)','opening determiner','self'],rotation=30,ha='right');axes[1].set_ylabel('margin loss (logits)');axes[1].set_title('b  L7H4 last-query source knockout');axes[1].axhline(0,color=MUTED,lw=.7)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_head_sources.{ext}')
    plt.close(fig)
    p=pd.read_csv(out/'recovery_probes.csv');s=pd.read_csv(out/'recovery_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    groups=['none','L8H1','L10H3','L12H7','L12H11','late_group']
    for j,(layer,prior) in enumerate([(7,False),(6,False),(7,True)]):
        names=groups if layer==7 and not prior else (['none','late_group'] if prior else ['none','L7H4'])
        for erase,color,offset in [(False,GRAY,-.18),(True,BLUE,.18)]:
            g=s[s.erase_layer.eq(layer)&s.erased.eq(erase)&s.all_prior.eq(prior)&s.structure.eq('pp+rc')&s.head_set.isin(names)].set_index('head_set').loc[names]
            axes[0,j].bar(np.arange(len(names))+offset,g.accuracy,width=.35,color=color,label='LEACE + head condition' if erase else 'head condition only')
            r=p[p.erase_layer.eq(layer)&p.erased.eq(erase)&p.all_prior.eq(prior)&p.probe_layer.eq(12)&p.head_set.isin(names)].set_index('head_set').loc[names]
            axes[1,j].bar(np.arange(len(names))+offset,r.test_acc,width=.35,color=color)
        for ax in axes[:,j]:ax.set_xticks(range(len(names)),[x.replace('_',' ') for x in names],rotation=30,ha='right');ax.set_ylim(0,1.05)
        axes[0,j].set_title(f'LEACE after block {layer}'+ ('; all earlier reads blocked' if prior else ''));axes[0,j].set_ylabel('agreement accuracy');axes[0,j].legend(fontsize=6)
        axes[1,j].set_ylabel('fresh layer-12 probe accuracy');axes[1,j].axhline(.5,color=MUTED,ls='--',lw=.7)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_conditioned_heads.{ext}')
    plt.close(fig)


def run(out,size):
    from huggingface_hub import snapshot_download
    if (out/'metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True);torch.manual_seed(0);torch.set_num_threads(4)
    cfg=load_config();tok,model=load_model(snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model']))
    model.set_attn_implementation('eager');df=load_data(cfg['data_dir']);df=df[df.source.eq('template')&df.condition.isin(['pp','rc'])].reset_index(drop=True)
    assert [(df.split==s).sum() for s in ['train','val','test']]==[927,192,224]
    test=df.split.eq('test').to_numpy();spans=token_spans(tok,df)
    records=align_tokens(tok,df)
    for r,s in zip(records,spans):r['last']=s['last']
    checks={'source_decomposition_max_abs':source_contributions(df,out)}
    checks.update(validate_attention_scope(model,tok,df,spans,records))
    # Original test cohort, not the synthetic 448-recipient patching cohort.
    with AttentionKnockout(model) as ko:base,base_x=collect(model,tok,df,spans,ko,[6,7,8,12],size)
    saved=pd.read_csv('results/mechanism/non_simple/joint_baseline_scores.csv').set_index('item_id').loc[df.loc[test,'item_id']]
    err=float(np.max(np.abs(base.loc[test,'logit_diff'].to_numpy()-saved.logit_diff.to_numpy())));assert err<.005;checks['saved_baseline_max_abs']=err
    base.to_csv(out/'baseline_scores.csv',index=False)
    scores=[];testdf=df.loc[test].reset_index(drop=True);testrecords=[r for r,t in zip(records,test) if t]
    for target in TARGETS:
        rec=[]
        with HeadSourceKnockout(model,target,record=rec) as ko:
            q,_=collect(model,tok,testdf,testrecords,ko,[7],size)
        if target=='none':
            err=float(np.max(np.abs(q.logit_diff-base.loc[test,'logit_diff'].to_numpy())));assert err<.005;checks['source_identity_max_abs']=err
        cursor=0;maxblocked=0.;normerr=0.
        for w in rec:
            for j,r in enumerate(testrecords[cursor:cursor+len(w)]):
                keys=source_keys(r,target)
                if keys:maxblocked=max(maxblocked,float(w[j,4,r['last'],keys].abs().max()))
            normerr=max(normerr,float((w.sum(-1)-1).abs().max()));cursor+=len(w)
        assert maxblocked==0 and normerr<2e-6
        checks['source_'+target]=dict(blocked_max_abs=maxblocked,attention_sum_error=normerr)
        q['source']=target;q['congruent']=testdf.congruent.to_numpy()
        q['baseline_logit_diff']=base.loc[test,'logit_diff'].to_numpy();q['baseline_correct']=base.loc[test,'correct'].to_numpy();scores.append(q)
        print('source',target,'accuracy',q.correct.mean(),flush=True)
    source=pd.concat(scores,ignore_index=True);source.to_csv(out/'source_items.csv',index=False)
    behavior_summary(source,['source']).to_csv(out/'source_summary.csv',index=False)
    mean=np.load('results/mechanism/head_validation/train_means.npz')['mean']
    meanids=np.load('results/mechanism/head_validation/train_means.npz')['train_item_ids']
    assert set(meanids)==set(df.loc[df.split.eq('train'),'item_id'])
    jobs=[]
    for L,groups in [(7,[('L8H1',[(8,1)]),('L10H3',[(10,3)]),('L12H7',[(12,7)]),('L12H11',[(12,11)]),('late_group',LATE)]),(6,[('L7H4',[(7,4)])])]:
        jobs += [(L,'none',[],False)]
        jobs += [(L,name,heads,False) for name,heads in groups]
        target=groups[-1][1]
        jobs += [(L,f'random_{seed}',random_heads(target,seed,set(target)),False) for seed in range(5)]
    jobs += [(7,'none',[],True),(7,'late_group',LATE,True)]
    # Freeze every head set and temporal boundary before any conditioned effects.
    pd.DataFrame([dict(erase_layer=L,head_set=name,heads=json.dumps(heads),all_prior=prior) for L,name,heads,prior in jobs]).to_csv(out/'head_sets.csv',index=False)
    items=[];probes=[];immediate={}
    cache=Path(cfg['acts_dir'])/'pythia-160m'/'source_recovery_float32';cache.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(revision=REVISION,item_ids=df.item_id.tolist(),
        head_sets_sha256=hashlib.sha256((out/'head_sets.csv').read_bytes()).hexdigest(),
        train_means_sha256=hashlib.sha256(Path('results/mechanism/head_validation/train_means.npz').read_bytes()).hexdigest(),
        erasers={str(L):hashlib.sha256(Path(f'results/mechanism/non_simple/erasers/layer{L:02d}_last_float32fit_leace.npz').read_bytes()).hexdigest() for L in [6,7]})
    manifest=cache/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=fingerprint:raise ValueError('Recovery cache provenance mismatch')
    manifest.write_text(json.dumps(fingerprint,indent=2)+'\n')
    for L,name,heads,prior in jobs:
        assert all(block>L for block,h in heads),'Head intervention must follow the erased block output'
        for erased in [False,True]:
            depths=sorted(set([L,L+1,12]))
            with ExitStack() as stack:
                if erased:stack.enter_context(intervene(model,L,AffineEdit.load(Path('results/mechanism/non_simple/erasers')/f'layer{L:02d}_last_float32fit_leace.npz')))
                attention=stack.enter_context(AttentionKnockout(model,layers=range(L+1,13),blocked=recovery_mask('all_prior'))) if prior else None
                if heads:
                    edit=stack.enter_context(HeadEdit(model,heads,None,mean,'mean'));adapter=MeanBatch(edit,attention)
                elif attention is not None:adapter=attention
                else:adapter=stack.enter_context(AttentionKnockout(model))
                score,x=collect(model,tok,df,spans,adapter,depths,size)
            key=f'L{L}_{name}_erased{int(erased)}_prior{int(prior)}'
            np.savez_compressed(cache/f'{key}.npz',item_id=df.item_id.to_numpy(),logit_diff=score.logit_diff.to_numpy(),**{f'layer_{depth}':v for depth,v in x.items()})
            for depth in depths:
                stats=linear_probe(x[depth],df);probes.append(dict(erase_layer=L,head_set=name,erased=erased,all_prior=prior,probe_layer=depth,**stats))
            q=score.loc[test].reset_index(drop=True);q['congruent']=testdf.congruent.to_numpy()
            q=q.assign(erase_layer=L,head_set=name,erased=erased,all_prior=prior,
                baseline_logit_diff=base.loc[test,'logit_diff'].to_numpy(),baseline_correct=base.loc[test,'correct'].to_numpy())
            items.append(q)
            # All downstream head manipulations leave the immediate post-eraser state identical.
            current=x[L]
            refkey=(L,erased)
            if refkey not in immediate:immediate[refkey]=current.copy()
            err=float(np.max(np.abs(current-immediate[refkey])));assert err<1e-5
            checks['immediate_post_edit_max_abs']=max(checks.get('immediate_post_edit_max_abs',0),err)
            print(key,'acc',q.correct.mean(),'final probe',probes[-1]['test_acc'],flush=True)
            pd.concat(items,ignore_index=True).to_csv(out/'recovery_items.csv',index=False)
            pd.DataFrame(probes).to_csv(out/'recovery_probes.csv',index=False)
    items=pd.concat(items,ignore_index=True)
    behavior_summary(items,['erase_layer','head_set','erased','all_prior']).to_csv(out/'recovery_summary.csv',index=False)
    contrasts=[]
    for L,name,heads,prior in jobs:
        if name=='none':continue
        basecells={(e,h):items[(items.erase_layer==L)&items.erased.eq(e)&items.head_set.eq(h)&items.all_prior.eq(prior)].set_index('item_id') for e in [False,True] for h in ['none',name]}
        b=basecells[False,'none'];er=basecells[True,'none'].loc[b.index];head=basecells[False,name].loc[b.index];joint=basecells[True,name].loc[b.index]
        q=b[['subject_lemma','condition']].reset_index();q['extra_head_loss_after_erasure']=er.logit_diff.to_numpy()-joint.logit_diff.to_numpy()
        q['interaction']=q.extra_head_loss_after_erasure-(b.logit_diff.to_numpy()-head.logit_diff.to_numpy())
        for structure,g in [('pp+rc',q),('pp',q[q.condition.eq('pp')]),('rc',q[q.condition.eq('rc')])]:
            contrasts.append(dict(erase_layer=L,head_set=name,all_prior=prior,structure=structure,
                extra_head_loss_after_erasure=g.extra_head_loss_after_erasure.mean(),interaction=g.interaction.mean(),**cluster_interval(g,'interaction')))
    pd.DataFrame(contrasts).to_csv(out/'recovery_interactions.csv',index=False)
    # Verify that no source/head/eraser hooks remain.
    with AttentionKnockout(model) as ko:end,_=collect(model,tok,df.iloc[:8],spans[:8],ko,[12],size)
    checks['cleanup_max_abs']=float(np.max(np.abs(end.logit_diff-base.logit_diff.iloc[:8])));assert checks['cleanup_max_abs']<.005
    paths=[Path('src/run_source_recovery.py'),Path('src/source_heads.py'),Path('src/head_interventions.py'),Path('src/run_recovery_attention.py'),Path('src/run_all_tokens.py'),Path('results/mechanism/heads/head_items.npz'),Path('results/mechanism/head_validation/train_means.npz'),Path('data/agreement_template.jsonl')]
    paths += [Path(f'results/mechanism/non_simple/erasers/layer{L:02d}_last_float32fit_leace.npz') for L in [6,7]]
    m=dict(model=cfg['model'],revision=REVISION,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device=str(next(model.parameters()).device),dtype=str(next(model.parameters()).dtype),n_train=927,n_val=192,n_test=224,
        indexing='LEACE after block L; head LxHy is block x-1, head y; all ablated heads strictly later than erased block',
        mean='fixed clean unconditional PP/RC training means; same intervention in head-only and LEACE+head cells',
        probe='fresh train-fit, validation-C-selected logistic probe in each condition; default threshold plus validation-calibrated and AUC diagnostics',
        all_prior='all heads: last query cannot read any earlier token in blocks L+1..12; self remains allowed',
        bootstrap=dict(n_draws=2000,seed=0,cluster='subject_lemma'),random_seeds=list(range(5)),
        validation=checks,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        versions={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn']})
    (out/'metadata.json').write_text(json.dumps(m,indent=2)+'\n');plot(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=4):
        if a.plot_only:plot(a.output)
        else:run(a.output,a.batch_size)
