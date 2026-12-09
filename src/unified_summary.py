"""R2 synthesis from saved measurements only: python -m src.unified_summary."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('results/mechanism/unified_summary')
SOURCES = dict(probe='results/probe_results.csv', erasure='results/mechanism/non_simple/joint_item_scores.csv',
               patch='results/mechanism/directional_patching/directional_summary.csv',
               heads='results/mechanism/head_validation/summary.csv', ranking='results/mechanism/heads/head_scores.csv')
SUBJECT, LAST, ORANGE, BLUE, GRAY = '#1baf7a', '#222222', '#eb6834', '#2a78d6', '#8a8984'


def interval(frame, n_boot=5000, seed=0):
    """Paired item-weighted mean loss; resample all seven noun clusters."""
    g = frame.groupby('subject_lemma').loss.agg(['sum', 'count']).to_numpy()
    rng = np.random.default_rng(seed)
    draw = g[rng.integers(len(g), size=(n_boot, len(g)))].sum(1)
    return np.quantile(draw[:, 0] / draw[:, 1], [.025, .975])


def prepare():
    tables = {k: pd.read_csv(v) for k, v in SOURCES.items()}
    probe = tables['probe'].copy()
    assert len(probe) == 26 and set(probe.pos) == {'subj', 'last'}
    assert not probe.duplicated(['pos', 'layer']).any()
    items = tables['erasure']
    items = items[items.erasure.eq('leace') & items.position.isin(['subj', 'last'])].copy()
    assert not items.duplicated(['position', 'layer', 'item_id']).any()
    reference = items[(items.position == 'last') & (items.layer == 0)].set_index('item_id')
    assert len(reference) == 224 and reference.subject_lemma.nunique() == 7
    rows = []
    for (pos, layer), g in items.groupby(['position', 'layer']):
        q = g.set_index('item_id').loc[reference.index]
        assert len(q) == 224
        np.testing.assert_allclose(q.baseline_logit_diff, reference.baseline_logit_diff, atol=0, rtol=0)
        g = g.assign(loss=g.baseline_logit_diff-g.logit_diff)
        lo, hi = interval(g)
        rows.append(dict(position=pos, layer=layer, n=224, margin_loss=g.loss.mean(), ci_low=lo, ci_high=hi))
    erased = pd.DataFrame(rows)
    patch = tables['patch']
    patch = patch[patch.condition.eq('pp_rc') & patch.recipient_number.eq(-1) & patch.method.isin(['full', 'probe'])].copy()
    assert patch.n.eq(448).all() and not patch.duplicated(['position', 'layer', 'method']).any()
    rank = tables['ranking'].assign(score=lambda x: x.gap_ref_train.abs()).nlargest(6, 'score')['head'].tolist()
    assert rank[0] == 'L7H4'
    h = tables['heads']
    h = h[h.structure.eq('pp+rc') & h.recipient_number.eq(-1) & h.selection.eq('train_top') & h.head_set.str.startswith('individual_')]
    h = h[((h.method == 'patch') & (h.donor_type == 'opposite_number')) | ((h.method == 'mean') & (h.donor_type == 'train_mean'))].copy()
    assert h.n_recipients.eq(448).all() and len(h) == 12
    return tables, probe, erased, patch, h, rank


def run(output=OUT):
    output = Path(output); (output/'figures').mkdir(parents=True, exist_ok=True)
    tables, probe, erased, patch, heads, rank = prepare()
    plt.rcParams.update({'font.family':'Arial', 'font.size':9, 'axes.labelsize':9, 'axes.titlesize':9,
        'xtick.labelsize':9, 'ytick.labelsize':9, 'legend.fontsize':9, 'axes.spines.top':False,
        'axes.spines.right':False, 'pdf.fonttype':42, 'axes.titlelocation':'left'})
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 6.0))
    evidence = []
    for pos, col, label in [('subj', SUBJECT, 'Subject'), ('last', LAST, 'Last')]:
        q = probe[probe.pos.eq(pos)].sort_values('layer')
        axs[0,0].plot(q.layer, 100*q.test_acc, color=col, label=label, lw=1.6)
        evidence.extend(dict(panel='A', cohort='238 original templates', n=238, position=pos, layer=int(x.layer), method='logistic', metric='test_accuracy_percent', value=100*x.test_acc, ci_low=np.nan, ci_high=np.nan) for x in q.itertuples())
        q = erased[erased.position.eq(pos)].sort_values('layer')
        axs[0,1].plot(q.layer, q.margin_loss, color=col, label=label, lw=1.6)
        axs[0,1].fill_between(q.layer, q.ci_low, q.ci_high, color=col, alpha=.12)
        evidence.extend(dict(panel='B', cohort='224 original PP/RC', n=224, position=pos, layer=int(x.layer), method='LEACE', metric='margin_loss_logits', value=x.margin_loss, ci_low=x.ci_low, ci_high=x.ci_high) for x in q.itertuples())
        for method, style in [('full','-'), ('probe','--')]:
            q = patch[patch.position.eq(pos) & patch.method.eq(method)].sort_values('layer')
            axs[1,0].plot(q.layer, q.margin_loss, color=col, ls=style, marker='o', ms=3, lw=1.5, label=label+(' full' if method=='full' else ' direction'))
            axs[1,0].fill_between(q.layer, q.ci_low, q.ci_high, color=col, alpha=.06)
            evidence.extend(dict(panel='C', cohort='448 strict-pair recipients', n=448, position=pos, layer=int(x.layer), method=method, metric='margin_loss_logits', value=x.margin_loss, ci_low=x.ci_low, ci_high=x.ci_high) for x in q.itertuples())
    xx = np.arange(6)
    for method, color, offset, label in [('patch',ORANGE,-.10,'Opposite patch'),('mean',BLUE,.10,'Mean ablation')]:
        q = heads[heads.method.eq(method)].set_index('head_set').loc[['individual_'+v for v in rank]]
        axs[1,1].errorbar(xx+offset, q.margin_loss, yerr=np.vstack([q.margin_loss-q.margin_loss_lo, q.margin_loss_hi-q.margin_loss]), fmt='o', color=color, ms=4, capsize=2, label=label)
        evidence.extend(dict(panel='D', cohort='448 strict-pair recipients', n=448, position='last', layer=int(name.split('H')[0][1:]), head=name, method=method, metric='margin_loss_logits', value=x.margin_loss, ci_low=x.margin_loss_lo, ci_high=x.margin_loss_hi) for name,x in zip(rank,q.itertuples()))
    axs[0,0].set(title='A  Readable information\n238 original test items', ylabel='Linear-probe accuracy (%)', ylim=(45,104))
    axs[0,0].axhline(50,color=GRAY,ls=':',lw=.8)
    axs[0,1].set(title='B  Sensitivity to LEACE\n224 matched PP/RC items', ylabel='Margin loss (logits)')
    axs[1,0].set(title='C  Prediction control by patching\n448 strict-pair recipients', ylabel='Margin loss (logits)', ylim=(-.4,9.8), yticks=[0,2,4,6,8])
    axs[1,1].set(title='D  Train-selected causal heads\n448 strict-pair recipients', ylabel='Margin loss (logits)', xticks=xx, xticklabels=rank, xlabel='Individual head (train ranking)')
    axs[1,1].tick_params(axis='x',rotation=35)
    axs[1,1].axvspan(-.4,.4,color=ORANGE,alpha=.09,zorder=0)
    for ax in [axs[0,0],axs[0,1],axs[1,0]]:
        ax.axvspan(6,7,color=GRAY,alpha=.12,zorder=0)
        ax.set(xlabel='Layer',xticks=[0,1,4,6,7,9,12],xlim=(-.3,12.3))
    for ax in [axs[0,1],axs[1,0],axs[1,1]]: ax.axhline(0,color=GRAY,ls=':',lw=.8)
    for ax in axs.flat: ax.legend(frameon=False,loc='best')
    axs[1,0].legend(frameon=False,loc='upper center',ncol=2,columnspacing=.9,handlelength=1.7)
    fig.subplots_adjust(left=.10,right=.98,bottom=.11,top=.92,wspace=.37,hspace=.57)
    for ext in ['png','pdf']: fig.savefig(output/'figures'/f'fig_unified_summary.{ext}',dpi=400)
    plt.close(fig)
    mapped = pd.DataFrame(evidence)
    mapped['source'] = mapped.panel.map({'A':SOURCES['probe'], 'B':SOURCES['erasure'], 'C':SOURCES['patch'], 'D':SOURCES['heads']})
    mapped['aggregation'] = mapped.panel.map({'A':'saved test_acc × 100', 'B':'mean(baseline_logit_diff − logit_diff); paired noun bootstrap', 'C':'saved margin_loss and ci_low/ci_high; pp_rc, recipient_number=-1', 'D':'saved margin_loss and margin_loss_lo/hi; train_top, pp+rc, recipient_number=-1'})
    mapped.to_csv(output/'evidence.csv',index=False)
    erased.to_csv(output/'erasure_summary.csv',index=False)
    manifest = dict(scope='R2 rendering and paired aggregation only; no model inference or probe fitting',
        display_width_inches=6.5, min_label_pt=9, dpi=400, bootstrap=dict(n=5000,seed=0,unit='subject noun lemma',estimator='item-weighted paired mean margin loss',clusters=7),
        sources={v:hashlib.sha256(Path(v).read_bytes()).hexdigest() for v in SOURCES.values()},
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        outputs={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [output/'evidence.csv', output/'erasure_summary.csv', *sorted((output/'figures').glob('fig_unified_summary.*'))]},
        interpretation='Cohorts are separate; no between-panel subtraction, causal-share ratio, or unique-circuit claim.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('R2 saved:', output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
