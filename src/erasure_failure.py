"""Attractor-congruence analysis of saved LEACE scores; no model forward passes.

Run: python -m src.erasure_failure
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .plots import BLUE, ORANGE, MUTED

PRIMARY = Path('results/mechanism/non_simple/joint_item_scores.csv')
SENSITIVITY = Path('results/mechanism/subject_item_scores.csv')
DATA = Path('data/agreement_template.jsonl')
OUT = Path('results/mechanism/erasure_failure')
METRICS = ['accuracy', 'mean_margin', 'baseline_accuracy', 'baseline_margin',
           'margin_change', 'negative_fraction', 'near_zero_025', 'near_zero_050']


def validate(frame, templates):
    """Require complete matched PP/RC cells and verify labels against source items."""
    d = frame[frame.erasure.eq('leace') & frame.position.isin(['subj', 'last']) &
              frame.condition.isin(['pp', 'rc'])].copy()
    expected = templates[templates.split.eq('test') & templates.condition.isin(['pp', 'rc'])]
    assert not d.duplicated(['position', 'layer', 'item_id']).any(), 'Duplicate item scores'
    assert d.congruent.notna().all(), 'Missing congruence'
    for col in ['logit_diff', 'baseline_logit_diff']:
        assert np.isfinite(d[col]).all(), f'Invalid {col}'
    assert (d.correct == d.logit_diff.gt(0)).all(), 'Incorrect score sign'
    assert (d.baseline_correct == d.baseline_logit_diff.gt(0)).all(), 'Incorrect baseline sign'
    assert set(d.position) == {'subj', 'last'}
    assert set(d.layer) == set(range(13))
    ref = expected.set_index('item_id')
    for _, g in d.groupby(['position', 'layer']):
        assert set(g.item_id) == set(expected.item_id), 'Incomplete cohort'
        a = g.set_index('item_id').loc[ref.index]
        for c in ['subject_lemma', 'subject_number', 'condition', 'congruent']:
            assert a[c].tolist() == ref[c].tolist(), f'Metadata mismatch: {c}'
        assert (a.congruent == ref.subject_number.eq(ref.attractor_number)).all()
    assert d.groupby('item_id').baseline_logit_diff.nunique().max() == 1, 'Unmatched baselines'
    return d.sort_values(['position', 'layer', 'item_id']).reset_index(drop=True)


def values(d):
    return np.column_stack([d.correct.astype(float), d.logit_diff,
        d.baseline_correct.astype(float), d.baseline_logit_diff,
        d.logit_diff - d.baseline_logit_diff, d.logit_diff.lt(0).astype(float),
        d.logit_diff.abs().le(.25).astype(float), d.logit_diff.abs().le(.5).astype(float)])


def summarize(d, n_boot=5000, seed=0):
    """Paired noun-lemma bootstrap, retaining all items of sampled lemmas."""
    rows = []
    for structure, sub in [('pp+rc', d), ('pp', d[d.condition.eq('pp')]), ('rc', d[d.condition.eq('rc')])]:
        for (pos, layer, congruent), g in sub.groupby(['position', 'layer', 'congruent']):
            X = values(g)
            lemmas = sorted(g.subject_lemma.unique())
            sums = np.stack([X[g.subject_lemma.eq(k)].sum(0) for k in lemmas])
            counts = np.array([g.subject_lemma.eq(k).sum() for k in lemmas])
            draws = np.random.default_rng(seed).integers(len(lemmas), size=(n_boot, len(lemmas)))
            boot = sums[draws].sum(1) / counts[draws].sum(1)[:, None]
            lo, hi = np.quantile(boot, [.025, .975], axis=0)
            row = dict(structure=structure, position=pos, layer=int(layer), congruent=bool(congruent),
                       n=len(g), n_lemmas=len(lemmas))
            for i, name in enumerate(METRICS):
                row.update({name:float(X[:, i].mean()), name+'_lo':float(lo[i]), name+'_hi':float(hi[i])})
            rows.append(row)
    return pd.DataFrame(rows)


def plot(summary, items, folder):
    colors = {True:BLUE, False:ORANGE}
    names = {True:'congruent', False:'incongruent'}
    fig, axes = plt.subplots(3, 2, figsize=(9, 8.5), constrained_layout=True)
    s = summary[summary.structure.eq('pp+rc')]
    for j, pos in enumerate(['subj', 'last']):
        for c in [True, False]:
            g = s[s.position.eq(pos) & s.congruent.eq(c)].sort_values('layer')
            for ax, metric in [(axes[0,j], 'accuracy'), (axes[1,j], 'mean_margin')]:
                ax.plot(g.layer, g[metric], color=colors[c], label=names[c], lw=1.5, marker='o', ms=3)
                ax.fill_between(g.layer, g[metric+'_lo'], g[metric+'_hi'], color=colors[c], alpha=.12, lw=0)
                b = 'baseline_accuracy' if metric == 'accuracy' else 'baseline_margin'
                ax.axhline(g[b].iloc[0], color=colors[c], ls=':', lw=1)
                ax.set_xticks(range(0,13,2)); ax.set_xlabel('erasure layer')
        axes[0,j].set_title(f'{"ab"[j]}  {"Subject" if pos == "subj" else "Last-token"} LEACE: accuracy')
        axes[0,j].set_ylim(-.03,1.04); axes[0,j].axhline(.5,color=MUTED,ls='--',lw=.7)
        axes[0,j].set_ylabel('agreement accuracy'); axes[0,j].legend(loc='lower left')
        axes[1,j].set_title(f'{"cd"[j]}  Signed verb margin')
        axes[1,j].axhline(0,color=MUTED,ls='--',lw=.8); axes[1,j].set_ylabel('correct − incorrect logit')
        ax = axes[2,j]
        for L, ls in [(1,'-'),(7,'--'),(12,':')]:
            for c in [True,False]:
                x = np.sort(items.loc[items.position.eq(pos) & items.layer.eq(L) & items.congruent.eq(c),'logit_diff'])
                ax.step(x, np.arange(1,len(x)+1)/len(x), where='post', color=colors[c], ls=ls,
                        label=f'L{L}, {names[c]}', lw=1.2)
        ax.axvline(0,color=MUTED,lw=.8); ax.axvspan(-.25,.25,color=MUTED,alpha=.1)
        ax.set_title(f'{"ef"[j]}  Item margin distributions: L1, L7, L12')
        ax.set_xlabel('correct − incorrect logit'); ax.set_ylabel('cumulative item fraction')
        ax.legend(fontsize=6, ncol=2, loc='upper left')
    for ext in ['png','pdf']:
        fig.savefig(folder/f'fig_erasure_failure.{ext}')
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(8,5.5),constrained_layout=True,sharey=True)
    for i, structure in enumerate(['pp','rc']):
        for j,pos in enumerate(['subj','last']):
            ax=axes[i,j]
            for c in [True,False]:
                g=summary[summary.structure.eq(structure)&summary.position.eq(pos)&summary.congruent.eq(c)]
                ax.plot(g.layer,g.mean_margin,color=colors[c],label=names[c],lw=1.5)
                ax.fill_between(g.layer,g.mean_margin_lo,g.mean_margin_hi,color=colors[c],alpha=.12,lw=0)
                ax.axhline(g.baseline_margin.iloc[0],color=colors[c],ls=':',lw=.8)
            ax.axhline(0,color=MUTED,ls='--',lw=.7)
            ax.set_title(f'{structure.upper()} · {pos}'); ax.set_xlabel('erasure layer'); ax.set_ylabel('signed verb margin'); ax.legend()
    for ext in ['png','pdf']: fig.savefig(folder/f'fig_erasure_failure_structures.{ext}')
    plt.close(fig)


def run(output=OUT):
    output=Path(output); (output/'figures').mkdir(parents=True,exist_ok=True)
    templates=pd.read_json(DATA,lines=True)
    d=validate(pd.read_csv(PRIMARY),templates)
    old=validate(pd.read_csv(SENSITIVITY),templates)
    summary=summarize(d); summary.to_csv(output/'summary.csv',index=False)
    coverage=d.drop_duplicates('item_id').groupby(['condition','congruent','subject_number']).agg(
        n=('item_id','size'),n_lemmas=('subject_lemma','nunique')).reset_index()
    coverage.to_csv(output/'coverage.csv',index=False)
    d.to_csv(output/'item_scores.csv',index=False)
    keys=['position','layer','item_id']
    paired=d.merge(old,on=keys,suffixes=('','_e1'),validate='one_to_one')
    sensitivity=[]
    for (pos,L,c),g in paired.groupby(['position','layer','congruent']):
        sensitivity.append(dict(position=pos,layer=int(L),congruent=bool(c),n=len(g),
            e2a_accuracy=g.correct.mean(),e1_accuracy=g.correct_e1.mean(),
            e2a_mean_margin=g.logit_diff.mean(),e1_mean_margin=g.logit_diff_e1.mean(),
            mean_margin_difference=(g.logit_diff-g.logit_diff_e1).mean(),
            max_item_margin_difference=(g.logit_diff-g.logit_diff_e1).abs().max()))
    pd.DataFrame(sensitivity).to_csv(output/'e1_sensitivity.csv',index=False)
    plot(summary,d,output/'figures')
    paths=[PRIMARY,SENSITIVITY,DATA,Path(__file__)]
    meta=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        inputs={str(p.resolve().relative_to(Path.cwd())):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        n_items=d.item_id.nunique(),layers=sorted(map(int,d.layer.unique())),
        positions=['subj','last'],n_boot=5000,seed=0,no_model_forward_passes=True,
        primary='E2a matched PP/RC train-only float32-activation fits; float64 fitting statistics',
        baseline='Matched per-item baseline from the same primary run',
        near_zero_thresholds_logits=[.25,.5],
        interpretation='Near-zero bins are descriptive, not evidence of blind guessing; two-verb conditional preference only.')
    (output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(coverage.to_string(index=False))
    print(summary[(summary.structure=='pp+rc')&summary.layer.isin([1,7,12])][['position','layer','congruent','accuracy','mean_margin','negative_fraction','near_zero_025']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT)
    run(p.parse_args().output)
