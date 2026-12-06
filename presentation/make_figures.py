"""Slide figures added for the final presentation.

Crops of saved report figures and two small bar charts drawn from saved CSVs.
No model inference. Run from the repository root:

    .venv/bin/python presentation/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

OUT = Path('presentation/figures')
REPORT = Path('results/report_figures')
MECH = Path('results/mechanism')
BLUE, GREEN, GRAY = '#2B78D3', '#1DAE7C', '#8A8A85'

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 1.4, 'savefig.dpi': 300})


def crop(src, box, name):
    im = Image.open(src)
    w, h = im.size
    im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).save(OUT / name)


def residual_gap():
    """R1: class-mean gap at layer 7 before/after last-token LEACE, train vs held-out (PP/RC)."""
    d = pd.read_csv(MECH / 'residual_diagnostics/summary.csv')
    d = d[(d.layer == 7) & (d.structure == 'pp+rc') & d.split.isin(['train', 'test'])]
    g = d.set_index(['condition', 'split']).mean_gap_l2
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = [0, 1]
    ax.bar([i - 0.19 for i in x], [g['clean', 'train'], g['clean', 'test']], 0.36, color=GRAY, label='Clean')
    ax.bar([i + 0.19 for i in x], [g['leace', 'train'], g['leace', 'test']], 0.36, color=BLUE, label='After LEACE')
    for i, v in zip(x, [g['leace', 'train'], g['leace', 'test']]):
        ax.text(i + 0.19, v + 0.06, '≈ 0' if v < 1e-3 else f'{v:.2f}', ha='center', va='bottom', fontsize=14)
    ax.set_xticks(x, ['Training nouns', 'Held-out nouns'])
    ax.set_ylabel('Class-mean gap (L2)')
    ax.set_ylim(0, 3.6)
    ax.legend(frameon=False, fontsize=13, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(OUT / 's11_residual_gap.png')
    plt.close(fig)


def conditioned_bars():
    """H4b: agreement and fresh layer-12 decoding after layer-7 LEACE (224 PP/RC test items)."""
    s = pd.read_csv(MECH / 'source_recovery/recovery_summary.csv')
    p = pd.read_csv(MECH / 'source_recovery/recovery_probes.csv')
    s = s[(s.erase_layer == 7) & (s.structure == 'pp+rc') & s.erased]
    p = p[(p.erase_layer == 7) & p.erased & (p.probe_layer == 12)]
    order = [('none', False), ('late_group', False), ('none', True), ('late_group', True)]
    labels = ['LEACE only', '+ ablate 4\nlate heads', '+ block\nearlier reads', '+ both']
    acc = [100 * s[(s.head_set == h) & (s.all_prior == a)].accuracy.item() for h, a in order]
    dec = [100 * p[(p.head_set == h) & (p.all_prior == a)].test_acc.item() for h, a in order]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    x = range(4)
    ax.bar([i - 0.19 for i in x], acc, 0.36, color=BLUE, label='Agreement accuracy')
    ax.bar([i + 0.19 for i in x], dec, 0.36, color=GREEN, label='Fresh layer-12 decoding')
    for i in x:
        ax.text(i - 0.19, acc[i] + 1, f'{acc[i]:.1f}', ha='center', va='bottom', fontsize=11)
        ax.text(i + 0.19, dec[i] + 1, f'{dec[i]:.1f}', ha='center', va='bottom', fontsize=11)
    ax.axhline(50, color=GRAY, lw=1, ls=':')
    ax.set_xticks(list(x), labels, fontsize=12)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title('After layer-7 LEACE, same 224 test sentences (%)', fontsize=14, pad=30)
    ax.legend(frameon=False, fontsize=12, loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    fig.savefig(OUT / 's11_conditioned_bars.png')
    plt.close(fig)


if __name__ == '__main__':
    crop(REPORT / 'fig06a_direction_geometry.png', (0, 0, 0.5, 1), 's9_direction_cosine.png')
    crop(REPORT / 'fig06b_head_identification.png', (0.5, 0, 1, 1), 's10_subject_attention.png')
    residual_gap()
    conditioned_bars()
    for name in ['s9_direction_cosine', 's10_subject_attention', 's11_residual_gap', 's11_conditioned_bars']:
        print(OUT / f'{name}.png', Image.open(OUT / f'{name}.png').size)
