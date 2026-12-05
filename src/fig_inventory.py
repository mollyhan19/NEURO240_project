"""F3: figures for interim-report numbers that had none (docs/plan.md). Saved results only, no model runs.

  fig_recovery_decoding       final-layer decoding after erasure, with and without attention knockouts
                              (E5; interim: "blocking all subsequent last-token attention ... 87.95%")
  fig_directional_asymmetry   directional patching split by donor direction
                              (E6; interim: probe-patch flips 46.88% sg->pl vs 87.67% pl->sg)

Run: python -m src.fig_inventory. Outputs: results/mechanism/figure_inventory/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .plots import AQUA, BLUE, GRAY, INK, LINE, MUTED, ORANGE

OUT = Path('results/mechanism/figure_inventory')
KNOCKOUT = {'none': ('no knockout', INK), 'determiner': ('block → "The" (control)', GRAY),
            'subject': ('block → subject', BLUE), 'all_prior': ('block → all earlier tokens', ORANGE)}
ERASE = {'last': 'last-token LEACE', 'joint': 'subject + last-token LEACE'}


def recovery_decoding(out):
    p = pd.read_csv('results/mechanism/recovery_attention/recovery_attention_probes.csv')
    p = p[p.probe_layer == 12]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True, constrained_layout=True)
    for ax, (mode, title) in zip(axes, ERASE.items()):
        for ko, (label, color) in KNOCKOUT.items():
            g = p[(p.erase_mode == mode) & (p.knockout == ko)].sort_values('erase_layer')
            ax.plot(g.erase_layer, g.test_acc, color=color, label=label, **LINE)
        ax.axhline(.5, color=MUTED, lw=.8, ls=(0, (3, 3)))
        ax.set_xticks(sorted(p.erase_layer.unique())); ax.set_xlabel('erasure layer (knockout from the next layer on)')
        ax.set_title(f'{"ab"[list(ERASE).index(mode)]}  {title}'); ax.set_ylim(.4, 1.02)
    axes[0].set_ylabel('layer-12 fresh probe accuracy')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, 0), ncol=4, fontsize=6.5)
    fig.text(0, -.13, 'PP + RC cohort (n = 224 test items). Knockouts remove attention from the last token at every layer '
             'after erasure. Erasure at layer 12 leaves no later layer for recovery.', color=MUTED, fontsize=6.5)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'fig_recovery_decoding.{ext}')
    plt.close(fig)


def directional_asymmetry(out):
    d = pd.read_csv('results/mechanism/directional_patching/directional_summary.csv')
    d = d[(d.condition == 'pp_rc') & (d.recipient_number >= 0) & d.method.isin(['full', 'probe', 'complement'])]
    method = {'full': ('full state', GRAY), 'probe': ('probe component', BLUE), 'complement': ('orthogonal complement', AQUA)}
    donor = {0: ('plural → singular', '-'), 1: ('singular → plural', '--')}   # recipient number 0 = singular recipient
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.6), sharex=True, constrained_layout=True)
    for j, pos in enumerate(['subj', 'last']):
        for m, (mlabel, color) in method.items():
            for r, (dlabel, ls) in donor.items():
                g = d[(d.position == pos) & (d.method == m) & (d.recipient_number == r)].sort_values('layer')
                kw = dict(LINE, ls=ls) if ls == '-' else dict(lw=1.5, ls=(0, (4, 2)))
                axes[0, j].plot(g.layer, g.flip_given_correct, color=color, label=f'{mlabel}, {dlabel}', **kw)
                axes[1, j].plot(g.layer, g.margin_loss, color=color, **kw)
        axes[0, j].set_title(f'{"ab"[j]}  patch at the {"subject" if pos == "subj" else "last"} token')
        axes[1, j].set_xlabel('layer'); axes[1, j].set_xticks(sorted(d.layer.unique()))
    axes[0, 0].set_ylabel('flip rate (baseline correct)'); axes[1, 0].set_ylabel('margin loss (logits)')
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, 0), ncol=3, fontsize=6.5)
    fig.text(0, -.1, 'Strict PP/RC pairs, 224 recipients per donor direction. Solid: plural donor patched into a singular '
             'recipient; dashed: singular donor into a plural recipient.', color=MUTED, fontsize=6.5)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'fig_directional_asymmetry.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    out = OUT / 'figures'; out.mkdir(parents=True, exist_ok=True)
    recovery_decoding(out)
    directional_asymmetry(out)
