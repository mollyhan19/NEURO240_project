"""Intervention figures, using the same colors and layout conventions as plots.py."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .plots import BLUE, GRAY, INK, LINE, ORANGE, STYLE, save


def figures(output='results/interventions'):
    out = Path(output)
    summary = pd.read_csv(out / 'causal_method_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for method in ['random_dir', 'probe_dir', 'leace']:
        d = summary[summary.erasure == method].sort_values('layer')
        style = {**LINE, **STYLE[method]}
        axes[0].plot(d.layer, d.effect, **style)
        axes[0].fill_between(d.layer, d.effect_ci_low, d.effect_ci_high, color=STYLE[method]['color'], alpha=.12, lw=0)
        axes[1].plot(d.layer, d.acc, **style)
        if method == 'random_dir':
            axes[1].fill_between(d.layer, d.acc - d.acc_seed_sd, d.acc + d.acc_seed_sd, color=GRAY, alpha=.25, lw=0)
    axes[0].axhline(0, color=INK, lw=.7)
    axes[0].set(title='a  Behavioral effect of erasure', ylabel='fraction of logit diff removed')
    axes[1].axhline(summary.baseline_acc.iloc[0], color=INK, ls='--', lw=1, label='no erasure')
    axes[1].set(title='b  Agreement accuracy', ylabel='test accuracy')
    axes[1].legend(loc='best', fontsize=6)
    for ax in axes:
        ax.set_xlabel('layer'); ax.set_xticks(sorted(summary.layer.unique()))
    fig.tight_layout()
    save(fig, str(out / 'figures/fig_causal'))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    original = summary[summary.erasure == 'none'].sort_values('layer')
    axes[0].plot(original.layer, original.original_probe_acc, color=INK, label='original probe', **LINE)
    for method in ['random_dir', 'probe_dir', 'leace']:
        d = summary[summary.erasure == method].sort_values('layer')
        axes[0].plot(d.layer, d.post_erasure_probe_acc, **{**LINE, **STYLE[method]})
        axes[1].plot(d.post_erasure_probe_acc, d.effect, **{**LINE, **STYLE[method]})
        for r in d.itertuples():
            if method != 'random_dir' and r.layer in (7, 9, 12):
                axes[1].annotate(str(r.layer), (r.post_erasure_probe_acc, r.effect), xytext=(4, 2), textcoords='offset points', fontsize=6)
    axes[0].axhline(.5, color=GRAY, ls='--', lw=.7)
    axes[0].set(title='a  Linear decodability after erasure', xlabel='layer', ylabel='fresh probe test accuracy')
    axes[0].set_xticks(original.layer); axes[0].legend(fontsize=6)
    axes[1].set(title='b  Decodability vs. behavioral effect', xlabel='post-erasure probe test accuracy', ylabel='fraction of logit diff removed')
    axes[1].axhline(0, color=GRAY, lw=.7)
    fig.tight_layout()
    save(fig, str(out / 'figures/fig_decodability_causal'))
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/interventions')
    figures(parser.parse_args().output)
