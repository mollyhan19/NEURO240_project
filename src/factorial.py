"""Paired 2 x 2 margin interaction from saved E2a PP/RC scores; no inference.

Run: python -m src.factorial --output results/mechanism/non_simple
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def interactions(scores):
    d=scores[(scores.erasure=='leace') & scores.position.isin(['subj','last','subj+last'])].copy()
    if set(d.condition) != {'pp','rc'}:
        raise ValueError('Use the matched E2a PP/RC cohort, not the full-sample E1 results')
    if d.duplicated(['layer','item_id','position']).any():
        raise ValueError('Duplicate factorial cells')
    cohort=set(d.item_id)
    if any(set(g.item_id)!=cohort for _,g in d.groupby('layer')):
        raise ValueError('Layers do not use the same factorial cohort')
    if (d.groupby('item_id').baseline_logit_diff.nunique()!=1).any():
        raise ValueError('Unmatched baseline across layers')
    keys=['layer','item_id','subject_lemma','condition']
    for _,g in d.groupby(['layer','item_id']):
        if set(g.position)!={'subj','last','subj+last'} or g.baseline_logit_diff.nunique()!=1:
            raise ValueError('Incomplete cells or unmatched baseline')
        if g.subject_lemma.nunique()!=1 or g.condition.nunique()!=1:
            raise ValueError('Inconsistent item metadata')
    cells=d.pivot(index=keys,columns='position',values='logit_diff').reset_index()
    base=d.groupby(keys).baseline_logit_diff.first().reset_index()
    result=cells.merge(base,on=keys,validate='one_to_one').rename(columns={'subj':'M_subject','last':'M_last','subj+last':'M_joint','baseline_logit_diff':'M_baseline'})
    result['interaction']=result.M_subject+result.M_last-result.M_baseline-result.M_joint
    return result


def summarize(items,n_boot=10000,seed=0):
    rows=[]
    for condition,g in [('all',items),*list(items.groupby('condition'))]:
        for L,b in g.groupby('layer'):
            clusters=b.groupby('subject_lemma').agg(total=('interaction','sum'),n=('interaction','size'),base=('M_baseline','sum'))
            values=clusters.to_numpy()
            rng=np.random.default_rng(seed)
            draws=values[rng.integers(len(values),size=(n_boot,len(values)))].sum(1)
            boot=draws[:,0]/draws[:,1]
            normalized=draws[:,0]/draws[:,2]
            rows.append(dict(layer=L,condition=condition,n=len(b),n_lemmas=len(clusters),
                M_baseline=b.M_baseline.mean(),M_subject=b.M_subject.mean(),M_last=b.M_last.mean(),M_joint=b.M_joint.mean(),
                interaction=b.interaction.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),
                normalized_interaction=b.interaction.mean()/b.M_baseline.mean(),
                normalized_ci_low=np.quantile(normalized,.025),normalized_ci_high=np.quantile(normalized,.975)))
    return pd.DataFrame(rows)


def plot(summary,out):
    import matplotlib.pyplot as plt
    from .plots import BLUE,AQUA,ORANGE,LINE,_layers
    fig,axes=plt.subplots(1,3,figsize=(9,2.7),constrained_layout=True,sharey=True)
    for ax,c,color in zip(axes,['all','pp','rc'],[BLUE,AQUA,ORANGE]):
        g=summary[summary.condition==c]
        ax.plot(g.layer,g.interaction,color=color,**LINE)
        ax.fill_between(g.layer,g.ci_low,g.ci_high,color=color,alpha=.15)
        ax.axhline(0,color='gray',lw=.8,ls='--');_layers(ax)
        ax.set_title('PP + RC' if c=='all' else c.upper())
    axes[0].set_ylabel('interaction I (logits)')
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_factorial.{ext}')
    plt.close(fig)


def main():
    from .run_interventions import hash_file
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/mechanism/non_simple/joint_item_scores.csv'))
    p.add_argument('--output',type=Path,default=Path('results/mechanism/non_simple'))
    p.add_argument('--bootstrap',type=int,default=10000)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);(a.output/'figures').mkdir(exist_ok=True)
    d=interactions(pd.read_csv(a.input));s=summarize(d,a.bootstrap)
    d.to_csv(a.output/'factorial_item_scores.csv',index=False);s.to_csv(a.output/'factorial_summary.csv',index=False)
    (a.output/'factorial_metadata.json').write_text(json.dumps(dict(input_hash=hash_file(a.input),source_hash=hash_file('src/factorial.py'),
        formula='M_subject + M_last - M_baseline - M_joint',units='logits',bootstrap=a.bootstrap,seed=0,
        resampling='paired noun-lemma clusters; item-weighted mean; pointwise percentile 95% intervals; no multiplicity adjustment',
        n_items_per_layer=d.item_id.nunique(),n_lemmas=d.subject_lemma.nunique(),model_forward_passes=0),indent=2)+'\n')
    plot(s,a.output)


if __name__=='__main__':main()
