"""Matched query-scope × layer-scope attention knockouts, with per-item scores.

Run: python -m src.run_attention_extension [--plot-only]
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import load_data
from .erasure_failure import summarize
from .plots import BLUE, ORANGE, AQUA, INK, MUTED, GRAY
from .run_followups import AttentionKnockout, block_pairs, score_knockout, token_spans, REVISION

OUT=Path('results/mechanism/attention_extension')
CONDITIONS={
    'last_single':('last','subj',False),
    'last_from':('last','subj',True),
    'after_single':('after','subj',False),
    'after_from':('after','subj',True),
    'determiner_from':('after','det',True),
}
LABELS={'last_single':'Last query, one layer','last_from':'Last query, L–12',
        'after_single':'All later queries, one layer','after_from':'All later queries, L–12',
        'determiner_from':'All later → The, L–12 (control)'}
COLORS=dict(zip(CONDITIONS,[BLUE,ORANGE,AQUA,INK,GRAY]))


def layer_set(name,L):
    if name not in CONDITIONS or not 1<=L<=12: raise ValueError('Invalid condition or layer')
    return list(range(L,13)) if CONDITIONS[name][2] else [L]


def aggregate(items):
    """Reuse the congruence analysis's paired noun-cluster bootstrap definitions."""
    pp=items[items.condition.isin(['pp','rc'])].rename(columns={'knockout':'position'})
    split=summarize(pp).rename(columns={'position':'knockout'})
    rows=[]
    for cohort,d in [('all',items),('pp+rc',items[items.condition.isin(['pp','rc'])])]:
        for (name,L),g in d.groupby(['knockout','layer']):
            # Each group has one row per held-out item, no seed replication.
            lemmas=sorted(g.subject_lemma.unique())
            x=np.column_stack([g.correct.astype(float),g.logit_diff,g.baseline_logit_diff-g.logit_diff])
            sums=np.stack([x[g.subject_lemma.eq(k)].sum(0) for k in lemmas])
            n=np.array([g.subject_lemma.eq(k).sum() for k in lemmas])
            ix=np.random.default_rng(0).integers(len(n),size=(5000,len(n)))
            b=sums[ix].sum(1)/n[ix].sum(1)[:,None]
            lo,hi=np.quantile(b,[.025,.975],axis=0)
            r=dict(cohort=cohort,knockout=name,layer=int(L),n=len(g),n_lemmas=len(lemmas),
                baseline_accuracy=g.baseline_correct.mean(),baseline_margin=g.baseline_logit_diff.mean(),
                margin_removed=1-g.logit_diff.mean()/g.baseline_logit_diff.mean())
            for j,k in enumerate(['accuracy','mean_margin','margin_loss']):
                r.update({k:x[:,j].mean(),k+'_lo':lo[j],k+'_hi':hi[j]})
            rows.append(r)
    return pd.DataFrame(rows),split


def plot(out):
    s=pd.read_csv(out/'summary.csv'); split=pd.read_csv(out/'congruence_summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),constrained_layout=True)
    for i,cohort in enumerate(['all','pp+rc']):
        for j,metric in enumerate(['accuracy','margin_loss']):
            ax=axes[i,j]
            for name in CONDITIONS:
                g=s[s.cohort.eq(cohort)&s.knockout.eq(name)].sort_values('layer')
                ax.plot(g.layer,g[metric],label=LABELS[name],color=COLORS[name],ls=':' if name=='determiner_from' else '-',lw=1.4)
                ax.fill_between(g.layer,g[metric+'_lo'],g[metric+'_hi'],color=COLORS[name],alpha=.07,lw=0)
            ax.set_title(f'{"abcd"[2*i+j]}  {"All templates (238)" if i==0 else "PP + RC (224)"}')
            ax.set_xlabel('knockout start / single layer L');ax.set_xticks(range(1,13))
            ax.set_ylabel('agreement accuracy' if j==0 else 'baseline − edited margin (logits)')
            ax.axhline(.5 if j==0 else 0,color=MUTED,lw=.7,ls='--')
            if j==0:
                ax.axhline(g.baseline_accuracy.iloc[0],color=MUTED,lw=.8,ls=':');ax.set_ylim(-.02,1.04)
    axes[0,1].legend(fontsize=6.5,loc='upper right')
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_attention_extension.{ext}')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,6),constrained_layout=True,sharey=True)
    for ax,name in zip(axes.flat,list(CONDITIONS)[:4]):
        for c,color in [(True,BLUE),(False,ORANGE)]:
            g=split[split.structure.eq('pp+rc')&split.knockout.eq(name)&split.congruent.eq(c)]
            ax.plot(g.layer,g.mean_margin,color=color,label='congruent' if c else 'incongruent',lw=1.5)
            ax.fill_between(g.layer,g.mean_margin_lo,g.mean_margin_hi,color=color,alpha=.12,lw=0)
            ax.axhline(g.baseline_margin.iloc[0],color=color,ls=':',lw=.8)
        ax.axhline(0,color=MUTED,ls='--',lw=.8);ax.set_title(LABELS[name]);ax.set_xlabel('layer L');ax.set_ylabel('correct − incorrect verb logit');ax.legend()
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_attention_congruence.{ext}')
    plt.close(fig)


def run(out,batch_size):
    from huggingface_hub import snapshot_download
    from .scoring import load_model
    out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    if (out/'item_scores.csv').exists():raise FileExistsError('Existing results: use --plot-only or a new --output')
    torch.manual_seed(0);torch.set_num_threads(4)
    cfg=load_config()
    snapshot=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,
                               allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(snapshot);model.set_attn_implementation('eager')
    data=load_data(cfg['data_dir']); saved=pd.read_csv('results/interventions/baseline_scores.csv')
    test=data.set_index('item_id').loc[saved.item_id].reset_index()
    assert test.split.eq('test').all() and len(test)==238 and test.item_id.is_unique
    spans=token_spans(tok,test)
    # Both candidate verbs must be one token, as required by score_knockout.
    assert all(len(tok.encode(' '+w,add_special_tokens=False))==1 for w in pd.concat([test.good_word,test.bad_word]).unique())
    with AttentionKnockout(model) as ko:base=score_knockout(model,tok,test,spans,ko,batch_size)
    err=float(np.max(np.abs(base.logit_diff-saved.logit_diff)))
    assert err<.005 and base.correct.tolist()==saved.correct.tolist(),f'Baseline mismatch {err}'
    # Singleton scoring checks batching; masks must visibly remove all targeted weights.
    with AttentionKnockout(model) as ko:single=score_knockout(model,tok,test.iloc[:4],spans[:4],ko,1)
    batch_err=float(np.max(np.abs(base.logit_diff.iloc[:4]-single.logit_diff)))
    assert batch_err<.005
    records={};mask_errors={}
    sample=test.iloc[:8];sp=spans[:8];T=max(s['last'] for s in sp)+1
    for name,(query,key,_) in CONDITIONS.items():
        records.clear()
        with AttentionKnockout(model,layers=layer_set(name,7),blocked=block_pairs(query,key),record=records) as ko:
            score_knockout(model,tok,sample,sp,ko,8)
        blocked=block_pairs(query,key)(sp,T)
        maximum=max(float(w[:, :, :T, :T].masked_select(blocked[:,None].expand_as(w)).abs().max())
                    for L,ws in records.items() if L in layer_set(name,7) for w in ws)
        assert maximum==0, 'Blocked attention is nonzero'
        mask_errors[name]=maximum
    rows=[]
    for name,(query,key,_) in CONDITIONS.items():
        for L in range(1,13):
            with AttentionKnockout(model,layers=layer_set(name,L),blocked=block_pairs(query,key)) as ko:
                d=score_knockout(model,tok,test,spans,ko,batch_size)
            assert d.item_id.tolist()==base.item_id.tolist() and np.isfinite(d.logit_diff).all()
            d=d.assign(knockout=name,layer=L,baseline_logit_diff=base.logit_diff,baseline_correct=base.correct)
            rows.append(d)
        print(f'{name} complete',flush=True)
    items=pd.concat(rows,ignore_index=True)
    assert not items.duplicated(['knockout','layer','item_id']).any()
    simple=items[items.condition.eq('simple')&~items.knockout.eq('determiner_from')]
    simple_err=float((simple.logit_diff-simple.baseline_logit_diff).abs().max());assert simple_err<.005
    items.to_csv(out/'item_scores.csv',index=False);base.to_csv(out/'baseline_scores.csv',index=False)
    summary,split=aggregate(items);summary.to_csv(out/'summary.csv',index=False);split.to_csv(out/'congruence_summary.csv',index=False)
    historical=pd.read_csv('results/followups/attention_knockout.csv')
    checks=[]
    for old,new,L,oldL in [('last_all','last_from',1,0),('after_all','after_from',1,0)]:
        a=historical[historical.knockout.eq(old)&historical.key.eq('subj')&historical.layer.eq(oldL)].iloc[0]
        b=summary[summary.cohort.eq('all')&summary.knockout.eq(new)&summary.layer.eq(L)].iloc[0]
        checks.append(dict(condition=new,old_accuracy=float(a.acc),new_accuracy=float(b.accuracy),
                           old_fraction_removed=float(a.effect),new_fraction_removed=float(b.margin_removed)))
    metadata=dict(model=cfg['model'],revision=REVISION,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device=str(next(model.parameters()).device),dtype=str(next(model.parameters()).dtype),attention='eager',
        n_items=len(base),n_pp_rc=int(test.condition.isin(['pp','rc']).sum()),seed=0,n_boot=5000,
        baseline_max_abs_error=err,batched_singleton_max_abs_error=batch_err,simple_noop_max_abs_error=simple_err,
        blocked_weight_max_abs=mask_errors,historical_endpoint_checks=checks,
        layers='L is attention in block L-1, writing residual layer L; suffix includes L through 12',
        queries='last real prefix token, or every real query strictly after final key subtoken',
        keys='all subject subtokens; determiner control The at index 1; all heads',
        versions={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','matplotlib']},
        hashes={str(p.resolve().relative_to(Path.cwd())):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path('src/run_followups.py'),Path('data/agreement_template.jsonl'),Path('results/interventions/baseline_scores.csv')]})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n');plot(out)
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--plot-only',action='store_true');args=p.parse_args()
    if args.plot_only:plot(args.output)
    else:run(args.output,args.batch_size)
