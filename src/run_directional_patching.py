"""Probe-coordinate and complementary activation patching on strict number pairs."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from threadpoolctl import threadpool_limits
from .config import ROOT,load_config
from .data import TARGET_VERBS
from .erasure import random_direction
from .interventions import intervene
from .mechanisms import DirectionalPatch,cluster_interval
from .probing import load_directions
from .run_followups import REVISION,last_logprobs
from .run_interventions import hash_file
from .run_patching import evaluate
from .run_subject import dump
from .scoring import load_model,encode_prefix,token_positions

LAYERS=[1,4,6,7,9,12]
SOURCE=Path('results/mechanism/patching')


def summarize(items):
    rows=[];seed_rows=[];matched=[]
    keys=['layer','position','case_id','recipient_id','pair_id','condition','recipient_lemma','recipient_number','donor_type','baseline_logit_diff','baseline_correct']
    # Random seeds are averaged per recipient, not counted as independent data.
    averaged=items.groupby(keys+['method'],dropna=False).agg(logit_diff=('logit_diff','mean'),correct=('correct','mean'),
        margin_loss=('margin_loss','mean'),flip=('flip_from_baseline','mean'),edit_l2=('edit_l2','mean'),
        kl_other=('kl_other','mean'),abs_margin_change=('abs_margin_change','mean')).reset_index()
    for (L,pos,method),g in averaged.groupby(['layer','position','method']):
        opp=g[g.donor_type=='opposite_number'].copy()
        controls=g[g.donor_type=='same_number'].groupby('recipient_id').agg(control_loss=('margin_loss','mean'),control_flip=('flip','mean')).reset_index()
        opp=opp.merge(controls,on='recipient_id',how='left',validate='one_to_one')
        opp['adjusted_margin_loss']=opp.margin_loss-opp.control_loss
        matched.append(opp)
        for cond,q in [('pp_rc',opp),*list(opp.groupby('condition'))]:
            for number,t in [(-1,q),(0,q[q.recipient_number==0]),(1,q[q.recipient_number==1])]:
                eligible=t.baseline_correct.sum()
                rows.append(dict(layer=L,position=pos,method=method,condition=cond,recipient_number=number,n=len(t),
                    baseline_accuracy=t.baseline_correct.mean(),accuracy=t.correct.mean(),mean_margin=t.logit_diff.mean(),
                    margin_loss=t.margin_loss.mean(),same_number_margin_loss=t.control_loss.mean(),adjusted_margin_loss=t.adjusted_margin_loss.mean(),
                    flip_given_correct=t.flip.sum()/eligible,same_flip_given_correct=t.control_flip.sum()/eligible if t.control_flip.notna().any() else np.nan,
                    mean_edit_l2=t.edit_l2.mean(),kl_other=t.kl_other.mean(),abs_margin_change=t.abs_margin_change.mean(),
                    **cluster_interval(t,'margin_loss',cluster='recipient_lemma')))
    for (L,pos,method,seed),g in items[items.donor_type=='opposite_number'].groupby(['layer','position','method','seed']):
        seed_rows.append(dict(layer=L,position=pos,method=method,seed=seed,accuracy=g.correct.mean(),margin_loss=g.margin_loss.mean(),
            flip_given_correct=g.flip_from_baseline.sum()/g.baseline_correct.sum(),mean_edit_l2=g.edit_l2.mean()))
    # Paired component effect relative to whole-state patch; no assumption of additivity.
    opposite=averaged[averaged.donor_type=='opposite_number']
    wide=opposite.pivot(index=['layer','position','recipient_id','recipient_lemma','condition','recipient_number'],columns='method',values='margin_loss').reset_index()
    wide['nonadditivity']=wide.full-wide.probe-wide.complement
    ratios=[]
    for (L,pos),g in wide.groupby(['layer','position']):
        for cond,q in [('pp_rc',g),*list(g.groupby('condition'))]:
            clusters=q.groupby('recipient_lemma')[['probe','complement','full']].sum().to_numpy()
            rng=np.random.default_rng(0);draw=clusters[rng.integers(len(clusters),size=(2000,len(clusters)))].sum(1)
            for method,j in [('probe',0),('complement',1)]:
                denominator=q.full.mean();ratio=q[method].mean()/denominator if abs(denominator)>=.1 else np.nan
                values=np.divide(draw[:,j],draw[:,2],out=np.full(len(draw),np.nan),where=np.abs(draw[:,2])>=.1*len(q))
                ratios.append(dict(layer=L,position=pos,condition=cond,method=method,full_margin_loss=denominator,
                    component_margin_loss=q[method].mean(),effect_ratio=ratio,
                    ratio_ci_low=np.nanquantile(values,.025) if np.isfinite(values).any() else np.nan,
                    ratio_ci_high=np.nanquantile(values,.975) if np.isfinite(values).any() else np.nan,
                    nonadditivity=q.nonadditivity.mean()))
    return pd.DataFrame(rows),pd.DataFrame(seed_rows),pd.concat(matched),pd.DataFrame(ratios)


def plot(out):
    import matplotlib.pyplot as plt
    from .plots import AQUA,BLUE,GRAY,ORANGE,LINE
    s=pd.read_csv(out/'directional_summary.csv');fig,axes=plt.subplots(2,2,figsize=(8,6),constrained_layout=True)
    for j,pos in enumerate(['subj','last']):
        for method,color in [('full',GRAY),('probe',BLUE),('complement',AQUA),('norm_random',ORANGE)]:
            g=s[(s.condition=='pp_rc')&(s.recipient_number==-1)&(s.position==pos)&(s.method==method)]
            axes[0,j].plot(g.layer,g.flip_given_correct,color=color,label=method,**LINE)
            axes[1,j].plot(g.layer,g.margin_loss,color=color,**LINE)
            axes[1,j].fill_between(g.layer,g.ci_low,g.ci_high,color=color,alpha=.1)
        axes[0,j].set(title=pos+' patch',ylabel='flip rate | baseline correct',ylim=(-.03,1.03),xlabel='layer')
        axes[1,j].set(ylabel='margin loss (logits)',xlabel='layer');axes[1,j].axhline(0,color=GRAY,lw=.8,ls='--')
    axes[0,0].legend(fontsize=8)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_directional_patching.{ext}',dpi=200)
    plt.close(fig)


def run(out,batch_size):
    os.chdir(ROOT);out=Path(out)
    if (out/'directional_metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4);cfg=load_config()
    path=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path)
    cases=pd.read_csv(SOURCE/'patch_cases.csv');cases=cases[cases.condition!='simple'].reset_index(drop=True)
    pool=pd.read_csv(SOURCE/'prefix_pool.csv');recipients=cases.drop_duplicates('recipient_id').reset_index(drop=True)
    sequences=[encode_prefix(tok,p) for p in pool.prefix]
    positions={'subj':[token_positions(tok,r.prefix,r.subj_char_start,r.subj_char_end)[0] for r in pool.itertuples()],
        'last':[len(s)-1 for s in sequences]}
    cache=Path(cfg['acts_dir'])/'pythia-160m/patching_float32'
    manifest=json.loads((cache/'manifest.json').read_text())
    assert manifest['revision']==REVISION and manifest['prefix_pool_hash']==hash_file(SOURCE/'prefix_pool.csv')
    assert manifest['dataset_hash']==hash_file('data/agreement_template.jsonl')
    acts={p:np.load(cache/f'{p}.npy',mmap_mode='r') for p in positions}
    weights=load_directions('results/probe_directions_pythia-160m.npz')
    baseline_lp=last_logprobs(model,tok,recipients.rename(columns={'recipient_prefix':'prefix'}),batch_size)
    baseline_index={x:i for i,x in enumerate(recipients.recipient_id)}
    baseline=pd.read_csv(SOURCE/'baseline_scores.csv').set_index('recipient_id')
    checks={}
    def close(name,a,b,tol=.005):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        checks[name]=dict(max_abs_error=err,tolerance=tol,passed=err<=tol)
        if err>tol:raise AssertionError(f'{name}: {err}')
    idx=torch.arange(len(recipients));good=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.good_word];bad=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.bad_word]
    close('matched_baseline',baseline_lp[idx,good]-baseline_lp[idx,bad],baseline.loc[recipients.recipient_id].logit_diff)
    full=pd.read_csv(SOURCE/'patch_item_scores.csv');full=full[(full.condition!='simple')&full.layer.isin(LAYERS)].copy()
    assert len(full)==len(cases)*2*len(LAYERS)
    full=full.assign(method='full',seed=-1);items=[full]
    pair_index={pair:i for i,pair in enumerate(TARGET_VERBS)}
    cases=cases.assign(verb_pair=[pair_index[(r.singular_verb,r.plural_verb)] for r in cases.itertuples()])
    for L in LAYERS:
        for pos in ['subj','last']:
            u=weights[pos][L];a=acts[pos][L]
            assert a.dtype==np.float32 and a.shape==(len(pool),768)
            for method,seed in [('probe',-1),('complement',-1),*[("norm_random",s) for s in range(5)]]:
                selected=cases if method!='norm_random' else cases[cases.donor_type=='opposite_number'].reset_index(drop=True)
                patch=DirectionalPatch(a,sequences,positions[pos],u,component='random' if method=='norm_random' else method,
                    random=None if seed<0 else random_direction(a.shape[1],seed))
                with intervene(model,L,patch,positions=patch.positions) as stats:
                    scored=evaluate(model,tok,selected,patch,baseline_lp,baseline_index,batch_size)
                ref=baseline.loc[scored.recipient_id]
                scored=scored.assign(layer=L,position=pos,method=method,seed=seed,baseline_logit_diff=ref.logit_diff.to_numpy(),
                    baseline_correct=ref.correct.to_numpy(),edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'])
                scored['margin_loss']=scored.baseline_logit_diff-scored.logit_diff
                scored['abs_margin_change']=scored.margin_loss.abs();scored['flip_from_baseline']=scored.baseline_correct&(scored.logit_diff<0)
                # Verify projected and complement edits algebraically in raw coordinates.
                if method=='probe':
                    delta=np.asarray(a[selected.donor_prefix_id])-np.asarray(a[selected.recipient_prefix_id]);unit=u/np.linalg.norm(u)
                    expected=np.abs(delta@unit)
                    close(f'projected_norm_L{L}_{pos}',scored.edit_l2,expected,.002)
                    probe_norm=scored.set_index('case_id').edit_l2
                elif method=='norm_random':close(f'norm_matched_L{L}_{pos}_seed{seed}',scored.edit_l2,probe_norm.loc[scored.case_id],.002)
                if pos=='subj' and L==12:close(f'final_subject_identity_{method}_{seed}',scored.logit_diff,scored.baseline_logit_diff)
                items.append(scored)
            pd.concat(items,ignore_index=True).to_csv(out/'directional_item_scores.csv',index=False)
            dump(out/'directional_validation.json',checks)
            print(f'layer {L}, {pos}: probe/complement and 5 random seeds complete',flush=True)
    items=pd.concat(items,ignore_index=True);s,seeds,paired,ratios=summarize(items)
    s.to_csv(out/'directional_summary.csv',index=False);seeds.to_csv(out/'directional_seed_summary.csv',index=False)
    paired.to_csv(out/'directional_paired_controls.csv',index=False);ratios.to_csv(out/'directional_effect_ratios.csv',index=False)
    close('hooks_removed',last_logprobs(model,tok,recipients.rename(columns={'recipient_prefix':'prefix'}).iloc[:16],16),baseline_lp[:16])
    dump(out/'directional_validation.json',checks);plot(out)
    dump(out/'directional_metadata.json',dict(model=cfg['model'],revision=REVISION,layers=LAYERS,seed=0,random_seeds=list(range(5)),
        device=str(next(model.parameters()).device),dtype='float32',batch_size=batch_size,n_recipients=len(recipients),n_cases=len(cases),
        direction='Original exported logistic coefficients in raw activation coordinates; normalized Euclidean projection; no scaler online',
        probe_patch='recipient + ((donor - recipient) dot u) u',complement_patch='recipient + (donor - recipient) - ((donor - recipient) dot u) u',
        random='Random unit vector; per-item probe edit norm; sign from donor-recipient projection on random vector; opposite-number donors only',
        baseline='Matched saved full-patching cohort; 448 PP/RC recipients, 443 baseline correct',bootstrap='2000 recipient noun clusters; donor crossed dependence not fully captured',
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas']},
        source_hashes={f:hash_file(f) for f in ['src/run_directional_patching.py','src/mechanisms.py','src/patching.py','src/run_patching.py','src/interventions.py','results/probe_directions_pythia-160m.npz','data/agreement_template.jsonl']},
        input_hashes={str(SOURCE/f):hash_file(SOURCE/f) for f in ['patch_cases.csv','prefix_pool.csv','baseline_scores.csv','patch_item_scores.csv']},status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/mechanism/directional_patching'))
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=4):
        if a.plot_only:plot(a.output)
        else:run(a.output,a.batch_size)
if __name__=='__main__':main()
