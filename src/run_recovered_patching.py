"""R4: condition-matched recovered-direction patching after full-precision L7 LEACE.

Run pilot first, then full. No historical outputs are overwritten.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
from .scoring import load_model, encode_prefix
from .interventions import AffineEdit, intervene, score_templates
from .probing import CS, fit, accuracy, raw_direction
from .patching import ActivationPatch, strict_difference
from .mechanisms import DirectionalPatch
from .erasure import random_direction
from .run_followups import last_logprobs
from .run_patching import evaluate, pool_readout

REVISION = '50f5173d932e8e61f858120bcb800b97af589f46'
OUT = Path('results/mechanism/recovered_patching')
CACHE = Path('acts/pythia-160m/recovered_patching_float32')
ERASER = Path('results/mechanism/non_simple/erasers/layer07_last_float32fit_leace.npz')
PAIR = Path('results/mechanism/patching')
LAYERS = [8, 9, 10, 11]
SOURCES = ['src/run_recovered_patching.py','src/mechanisms.py','src/patching.py','src/interventions.py','src/probing.py','src/run_patching.py','src/scoring.py']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def synchronize(model):
    if next(model.parameters()).device.type == 'mps': torch.mps.synchronize()


def close(checks,name,a,b,tol):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape != b.shape: raise AssertionError(f'{name}: shapes {a.shape} {b.shape}')
    err=float(np.max(np.abs(a-b))) if a.size else 0.
    checks[name]=dict(max_abs=err,tolerance=tol,passed=bool(np.isfinite(err) and err<=tol))
    if not checks[name]['passed']: raise AssertionError(f'{name}: {err} > {tol}')


def cases_and_data(tok):
    data=pd.read_json('data/agreement_template.jsonl',lines=True)
    df=data[data.condition.isin(['pp','rc'])].reset_index(drop=True)
    assert df.split.value_counts().to_dict()=={'train':927,'test':224,'val':192}
    nouns=[set(df.loc[df.split.eq(s),'subject_lemma']) for s in ['train','val','test']]
    assert all(not nouns[i]&nouns[j] for i in range(3) for j in range(i))
    cases=pd.read_csv(PAIR/'patch_cases.csv');cases=cases[cases.condition.isin(['pp','rc'])].reset_index(drop=True)
    assert len(cases)==1792 and cases.recipient_id.nunique()==448
    assert set(cases.recipient_lemma)==nouns[2] and set(cases.donor_lemma)<=nouns[2]
    pool=pd.read_csv(PAIR/'prefix_pool.csv')
    np.testing.assert_array_equal(pool.prefix_id,np.arange(len(pool)))
    for q in cases.itertuples():
        assert pool.iloc[q.recipient_prefix_id].prefix==q.recipient_prefix
        assert pool.iloc[q.donor_prefix_id].prefix==q.donor_prefix
        assert strict_difference(tok,q.recipient_prefix,q.donor_prefix)
    return df,cases,pool


@torch.no_grad()
def extract_condition(model,tok,df,size):
    """Capture all downstream states in one pass, after the already active eraser."""
    dev=next(model.parameters()).device
    values={L:[] for L in [7,8,9,10,11,12]};state={};handles=[]
    def capture(L):
        def hook(mod,args,out):state[L]=out[0] if isinstance(out,tuple) else out
        return hook
    try:
        for L in values:handles.append(model.gpt_neox.layers[L-1].register_forward_hook(capture(L)))
        for start in range(0,len(df),size):
            seq=[encode_prefix(tok,p) for p in df.prefix.iloc[start:start+size]]
            ids=torch.full((len(seq),max(map(len,seq))),tok.eos_token_id,dtype=torch.long,device=dev);mask=torch.zeros_like(ids)
            for j,s in enumerate(seq):ids[j,:len(s)]=torch.tensor(s,device=dev);mask[j,:len(s)]=1
            model(input_ids=ids,attention_mask=mask,use_cache=False)
            rows=torch.arange(len(seq),device=dev);last=mask.sum(1)-1
            for L in values:values[L].append(state[L][rows,last].float().cpu().numpy())
    finally:
        for h in handles:h.remove()
    return {L:np.concatenate(v) for L,v in values.items()}


def prepare(model,tok,edit,df,pool,out,size):
    CACHE.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(revision=REVISION,dtype='float32',attention='eager',erasure='full-precision PP/RC L7 last only',
        eraser_sha256=sha(ERASER),dataset_sha256=sha('data/agreement_template.jsonl'),prefix_pool_sha256=sha(PAIR/'prefix_pool.csv'),
        layers=[7,8,9,10,11,12],original_item_ids=df.item_id.tolist(),pool_prefix_ids=pool.prefix_id.tolist())
    manifest=CACHE/'manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['fingerprint']!=fingerprint: raise ValueError('R4 cache fingerprint mismatch; use a new cache directory')
        for f,h in old['files'].items():assert sha(CACHE/f)==h,f
    else:
        if any((CACHE/f).exists() for f in ['original.npz','pool.npz']):raise FileExistsError('Incomplete R4 cache; inspect before reuse')
        for name,frame,key in [('original',df,'item_id'),('pool',pool,'prefix_id')]:
            with intervene(model,7,edit):x=extract_condition(model,tok,frame,size)
            assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in x.values())
            np.savez_compressed(CACHE/f'{name}.npz',**{key:frame[key].to_numpy()},**{f'layer_{L}':v for L,v in x.items()})
            print(f'Cached {name}: {len(frame)} prefixes, L7–12',flush=True)
        dump(manifest,dict(fingerprint=fingerprint,files={f:sha(CACHE/f) for f in ['original.npz','pool.npz']},device=str(next(model.parameters()).device),batch_size=size))
    with np.load(CACHE/'original.npz') as z:
        np.testing.assert_array_equal(z['item_id'],df.item_id);original={L:z[f'layer_{L}'].copy() for L in [7,*LAYERS,12]}
    with np.load(CACHE/'pool.npz') as z:
        np.testing.assert_array_equal(z['prefix_id'],pool.prefix_id);pooled={L:z[f'layer_{L}'].copy() for L in [7,*LAYERS,12]}
    return original,pooled


def fit_recovered(df,states,pool,cases,pooled,out,layers):
    tr,va,te=[df.split.to_numpy()==s for s in ['train','val','test']];y=df.subject_number.to_numpy(int)
    existing=out/'recovered_directions.npz';saved=dict(np.load(existing)) if existing.exists() else {}
    rows=[];predictions=[]
    for L in layers:
        X=states[L].astype(np.float64)
        vals={C:accuracy(fit(X[tr],y[tr],C),X[va],y[va]) for C in CS};C=max(CS,key=lambda c:(vals[c],-c))
        scaler,clf=fit(X[tr],y[tr],C);w,b=raw_direction((scaler,clf))
        np.testing.assert_allclose(X@w+b,clf.decision_function(scaler.transform(X)),atol=1e-8,rtol=1e-8)
        md=X[tr][y[tr]==1].mean(0)-X[tr][y[tr]==0].mean(0)
        saved.update({f'logistic_{L}':w,f'intercept_{L}':np.array(b),f'classmean_{L}':md,
            f'scaler_mean_{L}':scaler.mean_,f'scaler_scale_{L}':scaler.scale_,f'C_{L}':np.array(C)})
        val=X[va]@w+b;candidates=np.r_[0.,-np.inf,np.unique(val),np.inf]
        threshold=max(candidates,key=lambda t:(balanced_accuracy_score(y[va],val>t),-abs(t)))
        metrics=dict(layer=L,C=C,train_acc=accuracy((scaler,clf),X[tr],y[tr]),val_acc=vals[C],
            logistic_raw_norm=float(np.linalg.norm(w)),classmean_norm=float(np.linalg.norm(md)),n_train=int(tr.sum()),n_val=int(va.sum()))
        recipients=cases.drop_duplicates('recipient_id')
        for cohort,Z,labels,ids in [('original_pp_rc',X[te],y[te],df.loc[te,'item_id'].to_numpy()),
            ('strict_pairs',pooled[L][recipients.recipient_prefix_id].astype(np.float64),recipients.recipient_number.to_numpy(),recipients.recipient_id.to_numpy())]:
            scores=Z@w+b
            rows.append(dict(**metrics,cohort=cohort,n=len(labels),test_acc=float(((scores>0)==labels).mean()),auc=float(roc_auc_score(labels,scores)),
                calibrated_acc=float(((scores>threshold)==labels).mean()),val_selected_threshold=float(threshold) if np.isfinite(threshold) else str(threshold)))
            predictions.extend(dict(layer=L,cohort=cohort,id=str(i),label=int(label),score=float(score)) for i,label,score in zip(ids,labels,scores))
    saved.update(train_item_ids=df.loc[tr,'item_id'].to_numpy(),validation_item_ids=df.loc[va,'item_id'].to_numpy(),training_labels=y[tr])
    np.savez(out/'recovered_directions.npz',**saved)
    for filename,new,keys in [('recovered_probe_metrics.csv',pd.DataFrame(rows),['layer','cohort']),('recovered_probe_predictions.csv',pd.DataFrame(predictions),['layer','cohort','id'])]:
        p=out/filename
        if p.exists():new=pd.concat([pd.read_csv(p),new],ignore_index=True).drop_duplicates(keys,keep='last')
        new.to_csv(p,index=False)
    return saved


@torch.no_grad()
def validate(model,tok,edit,df,cases,pool,original,pooled,baseline_lp,baseline,out,size):
    checks={};recipients=cases.drop_duplicates('recipient_id').reset_index(drop=True)
    frame=recipients.rename(columns={'recipient_prefix':'prefix','recipient_lemma':'subject_lemma','recipient_number':'subject_number'})
    frame=frame.assign(item_id=np.arange(len(frame)))
    with intervene(model,7,edit):
        with intervene(model,8,lambda h:h):identity=last_logprobs(model,tok,frame.iloc[:16],16)
        batched=score_templates(model,tok,frame.iloc[:8],8)
        singles=score_templates(model,tok,frame.iloc[:8],1)
    close(checks,'identity_LEACE_logits',identity.numpy(),baseline_lp[:16].numpy(),.005)
    close(checks,'batched_unbatched',batched.logit_diff,singles.logit_diff,.003)
    # Existing full-precision conditioned cache is a compatibility reference, never substituted.
    old_path=Path('acts/pythia-160m/source_recovery_float32/L7_none_erased1_prior0.npz')
    if old_path.exists():
        with np.load(old_path) as z:
            idx=pd.Index(z['item_id']).get_indexer(df.item_id);assert (idx>=0).all()
            close(checks,'condition_cache_L8',original[8],z['layer_8'][idx],.005)
    # Readout at final raw block output includes exactly one final LayerNorm.
    margins=pool_readout(model,tok,pooled[12][recipients.recipient_prefix_id],size)
    from .data import TARGET_VERBS
    vi={pair:i for i,pair in enumerate(TARGET_VERBS)}
    expected=np.array([margins[j,vi[(r.singular_verb,r.plural_verb)]]*(1 if r.recipient_number==0 else -1) for j,r in enumerate(recipients.itertuples())])
    close(checks,'cached_final_readout',expected,baseline.logit_diff,.005)
    # Inspect raw and erased layer-7 states in a small real forward pass.
    raw={};after={};dev=next(model.parameters()).device
    def capture(target):
        def hook(mod,args,out):target['h']=(out[0] if isinstance(out,tuple) else out).detach().clone()
        return hook
    pre=model.gpt_neox.layers[6].register_forward_hook(capture(raw),prepend=True)
    try:
        with intervene(model,7,edit):
            post=model.gpt_neox.layers[6].register_forward_hook(capture(after))
            try:last_logprobs(model,tok,frame.iloc[:8],8)
            finally:post.remove()
    finally:pre.remove()
    seq=[encode_prefix(tok,p) for p in frame.prefix.iloc[:8]];last=torch.tensor([len(s)-1 for s in seq],device=dev);ar=torch.arange(8,device=dev)
    close(checks,'cached_online_LEACE_algebra',edit.numpy(raw['h'][ar,last].cpu().numpy()),after['h'][ar,last].cpu().numpy(),.002)
    delta=(after['h']-raw['h']).abs();delta[ar,last]=0
    close(checks,'LEACE_other_tokens_unchanged',delta.cpu().numpy(),np.zeros(tuple(delta.shape)),0)
    assert sum(len(m._forward_hooks) for m in model.modules())==0
    checks['split_and_pair_alignment']=dict(passed=True,train=927,val=192,test=224,recipients=448)
    dump(out/'validation.json',checks)
    return checks


def cluster_summary(g):
    x=g.groupby('recipient_lemma').agg(loss=('margin_loss','sum'),adjusted=('adjusted_margin_loss','sum'),n=('recipient_id','size'),
        correct=('correct','sum'),flips=('flip','sum'),eligible=('baseline_correct','sum'),acc_change=('acc_change','sum'))
    z=x.to_numpy();rng=np.random.default_rng(0);draw=z[rng.integers(len(z),size=(2000,len(z)))].sum(1)
    answer=dict(n=len(g),n_clusters=len(x),margin_loss=g.margin_loss.mean(),adjusted_margin_loss=g.adjusted_margin_loss.mean(),
        baseline_accuracy=g.baseline_correct.mean(),accuracy=g.correct.mean(),accuracy_change=g.acc_change.mean(),mean_margin=g.logit_diff.mean(),
        flip_given_correct=g.flip.sum()/g.baseline_correct.sum() if g.baseline_correct.sum() else np.nan,
        same_number_margin_loss=g.control_loss.mean(),mean_edit_l2=g.edit_l2.mean())
    for name,values in [('margin_loss',draw[:,0]/draw[:,2]),('adjusted_margin_loss',draw[:,1]/draw[:,2]),('accuracy',draw[:,3]/draw[:,2]),('accuracy_change',draw[:,6]/draw[:,2])]:
        lo,hi=np.quantile(values,[.025,.975]);answer[name+'_lo']=lo;answer[name+'_hi']=hi
    if not g.control_loss.notna().all():
        answer['adjusted_margin_loss_lo']=np.nan;answer['adjusted_margin_loss_hi']=np.nan
    values=np.divide(draw[:,4],draw[:,5],out=np.full(len(draw),np.nan),where=draw[:,5]>0)
    answer.update(flip_lo=np.nanquantile(values,.025) if np.isfinite(values).any() else np.nan,flip_hi=np.nanquantile(values,.975) if np.isfinite(values).any() else np.nan)
    return answer


def summarize(items,out):
    keys=['layer','direction_type','method','case_id','recipient_id','recipient_lemma','recipient_number','condition','donor_type','baseline_logit_diff','baseline_correct']
    avg=items.groupby(keys,dropna=False).agg(logit_diff=('logit_diff','mean'),correct=('correct','mean'),margin_loss=('margin_loss','mean'),flip=('flip_from_baseline','mean'),edit_l2=('edit_l2','mean')).reset_index()
    rows=[];paired=[]
    for (L,direction,method),g in avg.groupby(['layer','direction_type','method']):
        q=g[g.donor_type.eq('opposite_number')].copy()
        c=g[g.donor_type.eq('same_number')].groupby('recipient_id').margin_loss.mean()
        q['control_loss']=q.recipient_id.map(c)
        q['adjusted_margin_loss']=q.margin_loss-q.control_loss
        q['acc_change']=q.correct-q.baseline_correct.astype(float)
        paired.append(q)
        for structure,part in [('pp_rc',q),*list(q.groupby('condition'))]:
            for number,t in [(-1,part),(0,part[part.recipient_number==0]),(1,part[part.recipient_number==1])]:
                for status,v in [('all',t),('correct',t[t.baseline_correct]),('incorrect',t[~t.baseline_correct])]:
                    if len(v):rows.append(dict(layer=L,direction_type=direction,method=method,condition=structure,recipient_number=number,baseline_status=status,**cluster_summary(v)))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);pd.concat(paired).to_csv(out/'paired_controls.csv',index=False)
    random=items[items.method.eq('norm_random')&items.donor_type.eq('opposite_number')]
    seeds=random.groupby(['layer','direction_type','seed']).agg(margin_loss=('margin_loss','mean'),accuracy=('correct','mean'),mean_edit_l2=('edit_l2','mean')).reset_index()
    seeds.to_csv(out/'random_seed_summary.csv',index=False)
    # Component non-additivity is descriptive; no exclusive causal-share interpretation.
    wide=pd.concat(paired).pivot(index=['layer','direction_type','recipient_id','recipient_lemma'],columns='method',values='margin_loss').reset_index()
    wide['nonadditivity']=wide.full-wide.probe-wide.complement
    wide.to_csv(out/'component_nonadditivity.csv',index=False)


def run(stage,out,size,secondary):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if stage=='full' and not (out/'pilot_complete.json').exists():raise RuntimeError('L8 pilot must pass first')
    if (out/'complete.json').exists():raise FileExistsError('Run complete; use a new output/cache for independent reruns')
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    start=time.perf_counter();path=snapshot_download('EleutherAI/pythia-160m',revision=REVISION,local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path);model.set_attn_implementation('eager');edit=AffineEdit.load(ERASER)
    df,cases,pool=cases_and_data(tok);original,pooled=prepare(model,tok,edit,df,pool,out,size)
    recipients=cases.drop_duplicates('recipient_id').reset_index(drop=True);baseline_index={v:i for i,v in enumerate(recipients.recipient_id)}
    sequences=[encode_prefix(tok,p) for p in pool.prefix];positions=[len(s)-1 for s in sequences]
    baseline_path=out/'baseline_scores.csv';lp_path=CACHE/'baseline_logprobs.npy'
    with intervene(model,7,edit):lp=last_logprobs(model,tok,recipients.rename(columns={'recipient_prefix':'prefix'}),size)
    good=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.good_word];bad=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.bad_word];idx=torch.arange(len(recipients))
    baseline=recipients[['recipient_id','recipient_lemma','recipient_number','condition']].copy();baseline['logit_diff']=(lp[idx,good]-lp[idx,bad]).numpy();baseline['correct']=baseline.logit_diff>0
    if baseline_path.exists():np.testing.assert_allclose(pd.read_csv(baseline_path).logit_diff,baseline.logit_diff,atol=.005,rtol=0)
    else:baseline.to_csv(baseline_path,index=False)
    # baseline log-probs are transient and need not be saved as a 90-MB artifact.
    checks=validate(model,tok,edit,df,cases,pool,original,pooled,lp,baseline,out,size)
    layers=[8] if stage=='pilot' else LAYERS
    weights=fit_recovered(df,original,pool,cases,pooled,out,[7,8] if stage=='pilot' else [7,*LAYERS,12])
    itempath=out/'item_scores.csv';items=[pd.read_csv(itempath)] if itempath.exists() else []
    timings=[]
    clean=pd.read_csv(PAIR/'baseline_scores.csv').set_index('recipient_id')
    base=baseline.set_index('recipient_id')
    for L in layers:
        full_shared=None
        for direction in ['logistic',*(['classmean'] if secondary else [])]:
            u=weights[f'{direction}_{L}'];a=pooled[L]
            jobs=[('full',-1),('probe',-1),('complement',-1),*[('norm_random',s) for s in range(5)]]
            for method,seed in jobs:
                if items and any(((x.layer==L)&(x.direction_type==direction)&(x.method==method)&(x.seed==seed)).any() for x in items):
                    if method=='full':full_shared=pd.concat(items).query('layer == @L and method == "full"').drop_duplicates('case_id')
                    continue
                if method=='full' and full_shared is not None:
                    scored=full_shared.copy();scored['direction_type']=direction;items.append(scored);continue
                selected=cases if method!='norm_random' else cases[cases.donor_type.eq('opposite_number')].reset_index(drop=True)
                patch=ActivationPatch(a,sequences,positions) if method=='full' else DirectionalPatch(a,sequences,positions,u,
                    component='random' if method=='norm_random' else method,random=random_direction(768,seed) if seed>=0 else None)
                t=time.perf_counter()
                with intervene(model,7,edit):
                    with intervene(model,L,patch,positions=patch.positions) as stats:scored=evaluate(model,tok,selected,patch,lp,baseline_index,size)
                synchronize(model);elapsed=time.perf_counter()-t
                ref=base.loc[scored.recipient_id]
                scored=scored.assign(layer=L,direction_type=direction,method=method,seed=seed,baseline_logit_diff=ref.logit_diff.to_numpy(),baseline_correct=ref.correct.to_numpy(),
                    clean_baseline_logit_diff=clean.loc[scored.recipient_id].logit_diff.to_numpy(),edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'])
                scored['margin_loss']=scored.baseline_logit_diff-scored.logit_diff
                scored['flip_from_baseline']=scored.baseline_correct&(scored.logit_diff<0)
                unit=(u/np.linalg.norm(u)).astype(np.float32);delta=a[selected.donor_prefix_id]-a[selected.recipient_prefix_id]
                if method in ['probe','norm_random']:close(checks,f'norm_L{L}_{direction}_{method}_{seed}',scored.edit_l2,np.abs(delta@unit),.002)
                if method=='probe':
                    along=np.outer(delta@unit,unit);recipient=a[selected.recipient_prefix_id]
                    close(checks,f'component_reconstruction_L{L}_{direction}',(recipient+along)+(recipient+delta-along)-recipient,a[selected.donor_prefix_id],.0001)
                assert sum(len(m._forward_hooks) for m in model.modules())==0
                if method=='full':full_shared=scored.copy()
                items.append(scored);pd.concat(items,ignore_index=True).to_csv(itempath,index=False)
                timings.append(dict(layer=L,direction_type=direction,method=method,seed=seed,n_cases=len(selected),seconds=elapsed))
                print(f'L{L} {direction} {method} seed {seed}: {elapsed:.2f}s',flush=True)
        dump(out/'validation.json',checks)
    merged=pd.concat(items,ignore_index=True);summarize(merged,out)
    timepath=out/'timings.csv';timing=pd.DataFrame(timings)
    if timepath.exists():timing=pd.concat([pd.read_csv(timepath),timing],ignore_index=True)
    timing.to_csv(timepath,index=False)
    source_hashes={p:sha(p) for p in SOURCES};common=dict(revision=REVISION,attention='eager',dtype='float32',fit='train-only standardized L2 logistic; raw coefficients online',
        device=str(next(model.parameters()).device),seed=0,random_seeds=list(range(5)),batch_size=size,
        train=927,val=192,original_test=224,strict_recipients=448,baseline='condition-matched L7 LEACE only',
        primary='recovered logistic',secondary_classmean=secondary,source_hashes=source_hashes,eraser_sha256=sha(ERASER),cache_manifest_sha256=sha(CACHE/'manifest.json'),
        input_hashes={str(PAIR/f):sha(PAIR/f) for f in ['patch_cases.csv','prefix_pool.csv','baseline_scores.csv']},
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure']},
        bootstrap='2000 noun-lemma clusters, seed0; seed/donor averages within recipient; seven clusters; donor crossed dependence incomplete',
        wall_seconds=time.perf_counter()-start,checks_passed=all(v.get('passed',False) for v in checks.values()),layers=sorted(merged.layer.unique().tolist()))
    if not common['checks_passed']:raise AssertionError('Validation did not pass')
    dump(out/('pilot_complete.json' if stage=='pilot' else 'complete.json'),common)
    print(stage,'complete',common['wall_seconds'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['pilot','full'],required=True)
    p.add_argument('--output',type=Path,default=OUT);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--secondary-classmean',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=4):run(a.stage,a.output,a.batch_size,a.secondary_classmean)
if __name__=='__main__':main()
