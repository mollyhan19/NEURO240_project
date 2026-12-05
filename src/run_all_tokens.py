"""Frame/position-specific all-token LEACE, conditional probes and recovery.

Run: python -m src.run_all_tokens --output results/mechanism/all_tokens
"""
import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .activations import get_blocks
from .config import ROOT,load_config
from .data import load_data
from .interventions import fit_edit,intervene_many,score_templates
from .probing import CS,fit,accuracy
from .run_followups import NormMatched,REVISION
from .run_interventions import hash_file,bootstrap
from .run_subject import dump
from .scoring import load_model,encode_prefix
from .token_roles import align_tokens,coverage


def linear_probe(X,df):
    tr,va,te=[df.split.to_numpy()==s for s in ['train','val','test']]
    y=df.subject_number.to_numpy(int)
    values={C:accuracy(fit(X[tr],y[tr],C),X[va],y[va]) for C in CS}
    C=max(CS,key=lambda c:(values[c],-c));scaler,clf=fit(X[tr],y[tr],C)
    scores=clf.decision_function(scaler.transform(X[te]));pred=clf.predict(scaler.transform(X[te]))
    majority=int(np.bincount(y[tr],minlength=2).argmax())
    val=clf.decision_function(scaler.transform(X[va]))
    candidates=np.r_[0.,-np.inf,np.unique(val),np.inf]
    best=max(candidates,key=lambda t:(balanced_accuracy_score(y[va],val>t),-abs(t)))
    return dict(C=C,train_acc=accuracy((scaler,clf),X[tr],y[tr]),val_acc=values[C],
        test_acc=float((pred==y[te]).mean()),balanced_acc=balanced_accuracy_score(y[te],pred),
        auc=roc_auc_score(y[te],scores),majority_acc=float((y[te]==majority).mean()),
        n_train=int(tr.sum()),n_val=int(va.sum()),n_test=int(te.sum()),
        n_test_0=int((y[te]==0).sum()),n_test_1=int((y[te]==1).sum()),
        coef_norm=float(np.linalg.norm(clf.coef_)),intercept=float(clf.intercept_[0]),
        test_score_range=float(np.ptp(scores)),val_score_range=float(np.ptp(val)),
        val_selected_threshold=float(best),val_threshold_balanced_acc=balanced_accuracy_score(y[va],val>best),
        test_threshold_balanced_acc=balanced_accuracy_score(y[te],scores>best))


def nonlinear_probe(X,df,seed):
    tr,va,te=[df.split.to_numpy()==s for s in ['train','val','test']]
    y=df.subject_number.to_numpy(int);scaler=StandardScaler().fit(X[tr])
    clf=MLPClassifier((64,),alpha=1e-2,max_iter=300,early_stopping=True,random_state=seed)
    with warnings.catch_warnings(record=True) as ws:
        clf.fit(scaler.transform(X[tr]),y[tr])
    pred=clf.predict(scaler.transform(X[te]));score=clf.predict_proba(scaler.transform(X[te]))[:,1]
    return dict(seed=seed,train_acc=float((clf.predict(scaler.transform(X[tr]))==y[tr]).mean()),
        val_acc=float((clf.predict(scaler.transform(X[va]))==y[va]).mean()),
        test_acc=float((pred==y[te]).mean()),balanced_acc=balanced_accuracy_score(y[te],pred),
        auc=roc_auc_score(y[te],score),n_iter=clf.n_iter_,warnings='; '.join(str(w.message) for w in ws))


def slot_selector(T,names):
    def positions(ids,mask):
        if not torch.all(mask.sum(1)==T):raise ValueError('Frame token length mismatch')
        return {name:torch.full((len(mask),),int(name),device=mask.device,dtype=torch.long) for name in names}
    return positions


def context(model,L,maps,T):
    return intervene_many(model,L,maps,slot_selector(T,maps)) if maps else nullcontext()


@torch.no_grad()
def extract_frame(model,tok,df,layers,batch_size):
    """Unquantized [N,T,d] arrays, captured after any intervention hook."""
    blocks=get_blocks(model);captured={};handles=[]
    seqs=[encode_prefix(tok,p) for p in df.prefix]
    T=len(seqs[0]);assert all(len(s)==T for s in seqs)
    result={L:np.empty((len(df),T,model.config.hidden_size),np.float32) for L in layers}
    try:
        for L in layers:
            module=model.get_input_embeddings() if L==0 else blocks[L-1]
            handles.append(module.register_forward_hook(lambda m,a,o,L=L:captured.__setitem__(L,o[0] if isinstance(o,tuple) else o)))
        dev=next(model.parameters()).device
        for start in range(0,len(df),batch_size):
            ids=torch.tensor(seqs[start:start+batch_size],device=dev)
            model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
            for L in layers:
                result[L][start:start+len(ids)]=captured[L].detach().float().cpu().numpy()
        assert all(np.isfinite(a).all() for a in result.values())
        return result
    finally:
        for h in reversed(handles):h.remove()


def summarize(items):
    rows=[]
    for (L,mode),d in items.groupby(['layer','method']):
        for c,g in [('all',d),*list(d.groupby('condition'))]:
            per=g.groupby(['item_id','subject_lemma']).agg(logit_diff=('logit_diff','mean'),
                baseline_logit_diff=('baseline_logit_diff','first'),correct=('correct','mean'),baseline_correct=('baseline_correct','first')).reset_index()
            effects=g.groupby('seed').apply(lambda q:1-q.logit_diff.mean()/q.baseline_logit_diff.mean(),include_groups=False)
            rows.append(dict(layer=L,method=mode,condition=c,n=len(per),n_seeds=g.seed.nunique(),
                baseline_acc=per.baseline_correct.mean(),acc=per.correct.mean(),
                mean_logit_diff=per.logit_diff.mean(),baseline_mean_logit_diff=per.baseline_logit_diff.mean(),
                effect=1-per.logit_diff.mean()/per.baseline_logit_diff.mean(),
                effect_seed_sd=effects.std(ddof=1) if len(effects)>1 else 0.,mean_edit_l2=g.edit_l2.mean(),**bootstrap(per)))
    return pd.DataFrame(rows)


def plot(out):
    import matplotlib.pyplot as plt
    from .plots import AQUA,BLUE,ORANGE,GRAY,LINE,_layers
    s=pd.read_csv(out/'all_token_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(10,5),constrained_layout=True)
    for j,c in enumerate(['all','pp','rc']):
        for m,color,label in [('joint',BLUE,'matched subject + last'),('all',ORANGE,'all tokens'),('norm_random',GRAY,'all-token norm-matched random')]:
            g=s[(s.condition==c)&(s.method==m)]
            for ax,key in zip(axes[:,j],['acc','effect']):ax.plot(g.layer,g[key],color=color,label=label,**LINE)
            axes[1,j].fill_between(g.layer,g.effect_ci_low,g.effect_ci_high,color=color,alpha=.1)
        axes[0,j].set_title('PP + RC' if c=='all' else c.upper())
        axes[0,j].axhline(.5,color=GRAY,lw=.8,ls='--')
        for ax in axes[:,j]:_layers(ax)
    axes[0,0].set_ylabel('agreement accuracy');axes[1,0].set_ylabel('fraction of margin removed')
    axes[0,0].legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_all_tokens.{ext}')
    plt.close(fig)
    p=pd.read_csv(out/'position_probes.csv')
    q=p[(p.state=='erased')&(p.probe=='linear')]
    names=frame_labels(out)
    fig,axes=plt.subplots(1,2,figsize=(9,2.7),constrained_layout=True,sharey=True)
    for frame,g in q.groupby('frame_id'):
        values=g.groupby('layer').balanced_acc.max()
        axes[0].plot(values.index,values.to_numpy(),marker='o',ms=4,label=names.get(frame,frame))
    audit_path=out/'linear_probe_audit.csv'
    if audit_path.exists():
        audit=pd.read_csv(audit_path)
        for frame,g in audit[audit.slot.astype(str)!='concat'].groupby('frame_id'):
            values=g.groupby('layer').test_threshold_balanced_acc.max()
            axes[1].plot(values.index,values.to_numpy(),marker='o',ms=4,label=names.get(frame,frame))
    for ax,title in zip(axes,['Default threshold','Validation-calibrated threshold']):
        ax.axhline(.5,color=GRAY,lw=.8,ls='--');ax.set(xlabel='erasure layer',title=title,ylim=(.4,.8))
        ax.legend(title='sentence frame',ncol=2,fontsize=6,title_fontsize=6)
    axes[0].set_ylabel('max single-slot balanced accuracy')
    fig.text(0,-.06,'After LEACE at every prefix token: fresh linear probe at each token position, best position per '
             'sentence frame (held-out nouns). Frames with few test items (n = 6) are noisy.',color=GRAY,fontsize=6.5)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_position_erasure.{ext}')
    plt.close(fig)


def frame_labels(out):
    """Readable names for role frames in frames.json, e.g. 'PP, 2-word prep.' or 'RC'."""
    path=out/'frames.json'
    if not path.exists():return {}
    names={}
    for fid,f in json.loads(path.read_text()).items():
        roles=[r.split(':') for r in f['roles']]
        if f['frame'].startswith('rc/'):name='RC'
        else:
            preps=len({r for r,_ in roles if r.startswith('prep_')})
            name=f'PP, {preps}-word prep.'
        attractor=sum(r=='attractor' for r,_ in roles)
        if attractor>1:name+=f', {attractor}-token attractor'
        names[fid]=f'{name} (n test {f["counts"]["test_0"]+f["counts"]["test_1"]})'
    return names


def linear_audit(out,batch_size=None):
    """Export per-slot and concatenated threshold diagnostics without inference."""
    position=pd.read_csv(out/'position_probes.csv')
    if 'test_score_range' not in position:
        if (out/'linear_probe_audit.csv').exists():return  # preserved earlier audit
        raise ValueError('Regenerate the experiment to obtain score-scale diagnostics')
    position=position[(position.state=='erased')&(position.probe=='linear')]
    multi=pd.read_csv(out/'multi_position_probes.csv')
    multi=multi[(multi.state=='erased')&(multi.probe=='linear')].assign(slot='concat')
    d=pd.concat([position,multi],ignore_index=True).rename(columns={'auc':'raw_auc','balanced_acc':'default_balanced_acc'})
    columns=['layer','frame_id','slot','C','coef_norm','intercept','test_score_range','val_score_range',
        'raw_auc','default_balanced_acc','val_selected_threshold','val_threshold_balanced_acc',
        'test_threshold_balanced_acc','n_val','n_test']
    d[columns].to_csv(out/'linear_probe_audit.csv',index=False)
    path=out/'all_token_metadata.json'
    if path.exists():
        meta=json.loads(path.read_text())
        default=position.balanced_acc if 'balanced_acc' in position else position.default_balanced_acc
        meta['position_specific_validation']={'n_slots_layers':len(position),
            'default_balanced_accuracy_min':float(default.min()),'default_balanced_accuracy_max':float(default.max()),
            'max_validation_calibrated_test_balanced_accuracy':float(d.test_threshold_balanced_acc.max()),
            'status':'PARTIAL' if (d.test_threshold_balanced_acc>.5).any() else 'NO_ABOVE_CHANCE_IN_TESTED_PROBES',
            'qualification':'Finite-sample, threshold-sensitive probe diagnostics do not establish absence of all linear information.'}
        dump(path,meta)


def run(out,layers,batch_size):
    os.chdir(ROOT);torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    out=Path(out)
    if (out/'all_token_metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True);(out/'erasers').mkdir(exist_ok=True)
    cfg=load_config();path=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,
        allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path)
    data=load_data(cfg['data_dir']);data=data[(data.source=='template')&(data.condition!='simple')].reset_index(drop=True)
    records=align_tokens(tok,data);tokens,counts=coverage(records)
    tokens.to_csv(out/'token_alignment.csv',index=False);counts.to_csv(out/'coverage.csv',index=False)
    supported=sorted(counts[counts.train_supported].frame.unique())
    frame_of={r['item_id']:r['frame'] for r in records};roles_of={r['frame']:r['roles'] for r in records}
    data=data.assign(frame=data.item_id.map(frame_of));excluded=data[~data.frame.isin(supported)]
    excluded[['item_id','split','condition','subject_lemma','subject_number','frame']].to_csv(out/'excluded_items.csv',index=False)
    data=data[data.frame.isin(supported)].reset_index(drop=True)
    data[['item_id','split','condition','subject_lemma','subject_number','frame']].to_csv(out/'cohort.csv',index=False)
    lemma_sets=[set(data.loc[data.split==s,'subject_lemma']) for s in ['train','val','test']]
    assert all(not lemma_sets[i]&lemma_sets[j] for i in range(3) for j in range(i))
    frames={f'f{i:02d}':(key,data[data.frame==key].reset_index(drop=True)) for i,key in enumerate(supported)}
    dump(out/'frames.json',{name:dict(frame=key,roles=roles_of[key],counts={f'{s}_{y}':len(g[(g.split==s)&(g.subject_number==y)]) for s in ['train','val','test'] for y in [0,1]}) for name,(key,g) in frames.items()})
    cache=Path(cfg['acts_dir'])/'pythia-160m'/'all_tokens_float32'
    cache.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(revision=REVISION,dataset_hash=hash_file('data/agreement_template.jsonl'),frames={n:g.item_id.tolist() for n,(_,g) in frames.items()},alignment_hash=hash_file(out/'token_alignment.csv'))
    manifest=cache/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=fingerprint:raise ValueError('All-token cache provenance mismatch')
    dump(manifest,fingerprint)
    for name,(key,g) in frames.items():
        missing=[L for L in layers if not (cache/f'{name}_layer{L:02d}.npy').exists()]
        if missing:
            values=extract_frame(model,tok,g,missing,batch_size)
            for L,X in values.items():np.save(cache/f'{name}_layer{L:02d}.npy',X)
    baseline=pd.concat([score_templates(model,tok,g[g.split=='test'],batch_size) for _,g in frames.values()]).sort_values('item_id').reset_index(drop=True)
    baseline.to_csv(out/'baseline_scores.csv',index=False);base=baseline.set_index('item_id')
    ref=pd.read_csv('results/mechanism/non_simple/joint_baseline_scores.csv').set_index('item_id').loc[baseline.item_id]
    checks={}
    def close(name,a,b,tol):
        err=float(np.abs(np.asarray(a)-np.asarray(b)).max());checks[name]=dict(max_abs_error=err,tolerance=tol,passed=err<=tol)
        if err>tol:raise AssertionError(f'{name}: {err} > {tol}')
    close('saved_baseline',baseline.logit_diff,ref.logit_diff,.005)
    items,probes,multi,recovery,nonlinear,magnitudes=[],[],[],[],[],[]
    def save():
        for name,rows in [('position_probes',probes),('multi_position_probes',multi),('all_token_recovery',recovery),('nonlinear_probes',nonlinear),('position_edit_magnitudes',magnitudes)]:
            if rows:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
        if items:pd.concat(items).to_csv(out/'all_token_item_scores.csv',index=False)
        dump(out/'all_token_validation.json',checks)
    for L in layers:
        for fi,(name,(key,g)) in enumerate(frames.items()):
            roles=roles_of[key];T=len(roles);tr=g.split.to_numpy()=='train';te=g.split.to_numpy()=='test';y=g.subject_number.to_numpy(int)
            X=np.load(cache/f'{name}_layer{L:02d}.npy')
            assert X.dtype==np.float32 and X.shape==(len(g),T,768) and np.isfinite(X).all()
            maps={str(j):fit_edit(X[tr,j],y[tr],'leace') for j in range(T)}
            for j,e in maps.items():e.save(out/'erasers'/f'layer{L:02d}_{name}_slot{int(j):02d}.npz')
            subject=max(j for j,r in enumerate(roles) if r.startswith('subject:'))
            joint={str(j):maps[str(j)] for j in [subject,T-1]}
            gt=g[g.split=='test'].reset_index(drop=True)
            def score(mode,edits,seed=0):
                with context(model,L,edits,T) as stats:
                    scored=score_templates(model,tok,gt,batch_size)
                b=base.loc[scored.item_id]
                return scored.assign(layer=L,method=mode,seed=seed,frame_id=name,
                    baseline_logit_diff=b.logit_diff.to_numpy(),baseline_correct=b.correct.to_numpy(),
                    edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'],n_edited_tokens=stats['n_edited_tokens'])
            all_scored=score('all',maps);items.append(all_scored);items.append(score('joint',joint))
            if L==layers[0]:
                small=gt.iloc[:min(8,len(gt))]
                with context(model,L,{j:lambda h:h for j in maps},T):identity=score_templates(model,tok,small,batch_size)
                close(f'{name}_identity',identity.logit_diff,base.loc[identity.item_id].logit_diff,1e-5)
                with context(model,L,maps,T):a=score_templates(model,tok,small,batch_size)
                with context(model,L,maps,T):b=score_templates(model,tok,small,1)
                close(f'{name}_batching',a.logit_diff,b.logit_diff,.005)
            with context(model,L,maps,T):edited=extract_frame(model,tok,g,range(L,13),batch_size)
            E=edited[L]
            reference=np.stack([maps[str(j)].numpy(X[:,j]) for j in range(T)],axis=1)
            close(f'layer{L}_{name}_online_math',E,reference,.002)
            for j,role in enumerate(roles):
                keys=dict(layer=L,frame_id=name,condition=g.condition.iloc[0],slot=j,role=role)
                for state,V in [('baseline',X[:,j]),('erased',E[:,j])]:
                    probes.append(dict(**keys,state=state,probe='linear',**linear_probe(V,g)))
                diff=E[te,j]-X[te,j]
                means=[E[tr & (y==v),j].astype(np.float64).mean(0) for v in [0,1]]
                magnitudes.append(dict(**keys,mean_edit_l2=np.linalg.norm(diff,axis=1).mean(),
                    train_class_mean_difference_l2=np.linalg.norm(means[1]-means[0])))
            for state,V in [('baseline',X),('erased',E)]:
                multi.append(dict(layer=L,frame_id=name,condition=g.condition.iloc[0],state=state,probe='linear',**linear_probe(V.reshape(len(g),-1),g)))
            for k in range(L,13):
                recovery.append(dict(erase_layer=L,probe_layer=k,frame_id=name,condition=g.condition.iloc[0],method='all',**linear_probe(edited[k][:,-1],g)))
            with context(model,L,joint,T):joint_values=extract_frame(model,tok,g,range(L,13),batch_size)
            for k in range(L,13):
                recovery.append(dict(erase_layer=L,probe_layer=k,frame_id=name,condition=g.condition.iloc[0],method='joint',**linear_probe(joint_values[k][:,-1],g)))
            if L==6:
                for slot in list(range(T))+['concat']:
                    for state,V in [('baseline',X),('erased',E)]:
                        V=V.reshape(len(g),-1) if slot=='concat' else V[:,slot]
                        for seed in range(3):
                            nonlinear.append(dict(layer=L,frame_id=name,condition=g.condition.iloc[0],
                                slot=slot,role='all positions' if slot=='concat' else roles[slot],state=state,
                                probe='mlp64',n_train=int(tr.sum()),n_val=int((g.split=='val').sum()),n_test=int(te.sum()),
                                **nonlinear_probe(V,g,seed)))
            for seed in range(5):
                controls={}
                for j,e in maps.items():
                    rng=np.random.default_rng(np.random.SeedSequence([seed,fi,int(j)]));u=rng.standard_normal(768);u/=np.linalg.norm(u)
                    controls[j]=NormMatched(e,u,X[tr,int(j)].astype(np.float64).mean(0))
                random=score('norm_random',controls,seed)
                close(f'layer{L}_{name}_norm_seed{seed}',all_scored.edit_l2,random.edit_l2,1e-4)
                items.append(random)
            assert (all_scored.n_edited_tokens==T).all()
            close(f'layer{L}_{name}_hooks_removed',score_templates(model,tok,gt,batch_size).logit_diff,base.loc[gt.item_id].logit_diff,1e-5)
            save();print(f'layer {L}, {name}: behavior, per-slot probes and recovery complete',flush=True)
        summarize(pd.concat(items)).to_csv(out/'all_token_summary.csv',index=False)
    plot(out)
    dump(out/'all_token_metadata.json',dict(model=cfg['model'],revision=REVISION,layers=layers,
        cohort_counts=data.split.value_counts().to_dict(),excluded_counts=excluded.split.value_counts().to_dict(),
        test_conditions=data[data.split=='test'].condition.value_counts().to_dict(),
        strategy='separate affine LEACE for each supported role frame and absolute token slot, including BOS',
        support_rule='training-only: >=10 singular and >=10 plural examples in a frame; no pooled fallback',
        fit='float64 statistics on unquantized float32 activations; online float32 MPS',
        nonlinear='layer 6 only; MLP64, alpha=.01, max_iter=300, early stopping on internal training split, seeds 0-2; fixed hyperparameters',
        nonlinear_caution='concat MLP has more input parameters; greater accuracy does not alone establish a joint-only code',
        seed=0,random_seeds=list(range(5)),bootstrap=2000,device=str(next(model.parameters()).device),
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure']},
        source_hashes={p:hash_file(p) for p in ['src/run_all_tokens.py','src/token_roles.py','src/interventions.py','src/probing.py','data/agreement_template.jsonl']},
        cache_manifest_hash=hash_file(manifest),status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/mechanism/all_tokens'))
    p.add_argument('--layers',type=int,nargs='+',default=[1,4,6,7,9,12])
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=4):
        if a.plot_only:plot(a.output)
        elif a.audit_only:
            linear_audit(a.output,a.batch_size)
            plot(a.output)
        else:
            run(a.output,sorted(set(a.layers)),a.batch_size)
            linear_audit(a.output,a.batch_size)
            plot(a.output)


if __name__=='__main__':main()
