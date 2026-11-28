"""Experimental setup figure: example sentences, token positions, and what
LEACE vs. probe-direction ablation remove. Run: python -m src.setup_figure

Writes results/followups/figures/fig_setup.{png,pdf}. All sentences are real dataset items;
panel c is computed on a 2-D synthetic example with the same fitting code as the experiments.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from .config import ROOT
from .plots import AQUA, BLUE, GRAY, INK, MUTED, ORANGE

SG, PL = GRAY, AQUA   # number colors, used for nouns (a, b) and classes (c)
OUT = Path('results/followups/figures')

# (condition, [(text, role)], good, bad, item_id). role: subj_sg/subj_pl/attr_sg/attr_pl/None.
EXAMPLES = [
    ('simple', [('The', None), ('dog', 'sg')], 'was', 'were', 0),
    ('simple', [('The', None), ('dogs', 'pl')], 'are', 'is', 17),
    ('prep. phrase', [('The', None), ('dog', 'sg'), ('next to the', None), ('rivers', 'pl_attr')], 'is', 'are', 8),
    ('rel. clause', [('The', None), ('dog', 'sg'), ('that the', None), ('boys', 'pl_attr'), ('like', None)],
     'has', 'have', 15),
]
TOKENS = ['<bos>', 'The', 'dog', 'next', 'to', 'the', 'rivers']   # Pythia tokens of item 8
SUBJ, LAST = 2, 6
# (label, {token index: marker}, group). Markers: 'probe' read, 'edit' erase/patch, 'block' attention cut.
ROWS = [
    ('probe (read number)', {SUBJ: 'probe', LAST: 'probe'}, 'done'),
    ('erase: last token (main run, B3–B5, E3)', {LAST: 'edit'}, 'done'),
    ('block attention to subject (E5)', {SUBJ: 'block'}, 'done'),
    ('erase: subject (E1)', {SUBJ: 'edit'}, 'done'),
    ('erase: subject + last (E2a)', {SUBJ: 'edit', LAST: 'edit'}, 'done'),
    ('erase: all tokens (E2b)', {i: 'edit' for i in range(LAST + 1)}, 'done'),
    ('patch both directions (E4)', {SUBJ: 'patch', LAST: 'patch'}, 'done'),
]


def _write(ax, x, y, pieces, gap=.022):
    """Draw (text, kwargs) pieces left to right, measuring each rendered width."""
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    for text, kw in pieces:
        t = ax.text(x, y, text, va='center', **{'fontsize': 7.5, 'color': INK, **kw})
        x = inv.transform((t.get_window_extent(renderer).x1, 0))[0] + gap
    return x


def _sentences(ax):
    ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(-.1, 1)
    ax.set_title('a  Subject number sets the verb')
    look = {'sg': dict(color=SG, fontweight='bold'), 'pl': dict(color=PL, fontweight='bold'),
            'pl_attr': dict(color=PL, fontstyle='italic'), 'sg_attr': dict(color=SG, fontstyle='italic')}
    for r, (cond, words, good, bad, _) in enumerate(EXAMPLES):
        y = .8 - r * .22
        ax.text(0, y + .085, cond, color=MUTED, fontsize=6, va='center')
        pieces = [(text, look.get(role, {})) for text, role in words]
        pieces += [('→', dict(color=MUTED)), (good, dict(fontweight='bold')), (f'/ *{bad}', dict(color=MUTED))]
        _write(ax, 0, y, pieces)
    _write(ax, 0, .02, [('bold = subject, italic = attractor', dict(color=MUTED, fontsize=6.5))])
    _write(ax, 0, -.08, [('color = number:', dict(color=MUTED, fontsize=6.5)),
                         ('singular', dict(color=SG, fontsize=6.5, fontweight='bold')),
                         ('plural', dict(color=PL, fontsize=6.5, fontweight='bold'))])


def _tokens(ax):
    n, step = len(TOKENS), 1.5
    xs = [i * step for i in range(n)]
    ax.set_xlim(-6.4, xs[-1] + 2.6); ax.set_ylim(-len(ROWS) - 1.5, 2.0); ax.axis('off')
    ax.set_title('b  Where we read and intervene')
    for i, t in enumerate(TOKENS):
        fc = {SUBJ: SG, LAST: PL}.get(i)
        ax.add_patch(FancyBboxPatch((xs[i] - .68, .55), 1.36, .8, boxstyle='round,pad=0.02,rounding_size=0.12',
                                    fc=fc or 'none', ec=MUTED, lw=.6, alpha=.35 if fc else 1))
        ax.text(xs[i], .95, t, ha='center', va='center', fontsize=6, color=INK)
    ax.text(xs[SUBJ], 1.65, 'subject', ha='center', fontsize=6, color=INK)
    ax.text(xs[LAST], 1.65, 'last = attractor', ha='center', fontsize=6, color=INK)
    ax.annotate('', xy=(xs[-1] + 1.15, .95), xytext=(xs[-1] + .65, .95),
                arrowprops=dict(arrowstyle='->', color=MUTED, lw=.8))
    ax.text(xs[-1] + 1.2, .95, 'is / *are', fontsize=6.5, va='center', color=INK)
    for r, (label, marks, group) in enumerate(ROWS):
        y = -r - .45
        ax.text(-.8, y, label, ha='right', va='center', fontsize=6, color=INK if group == 'done' else MUTED)
        ax.plot([-.6, xs[-1] + .6], [y, y], color='#e6e5e0', lw=.6, zorder=0)
        for i, kind in marks.items():
            x = xs[i]
            if kind == 'probe':
                ax.plot(x, y, 'o', ms=5, mfc='white', mec=INK, mew=1.1)
            elif kind == 'edit':
                ax.plot(x, y, 'o', ms=5, color=BLUE)
            elif kind == 'patch':
                ax.plot(x, y, 's', ms=4.5, color=ORANGE)
            elif kind == 'block':
                ax.plot(x, y, 'x', ms=5.5, mew=1.4, color=INK)
                for q in range(i + 1, n):
                    ax.annotate('', xy=(x + .2, y + .15), xytext=(xs[q], y + .15),
                                arrowprops=dict(arrowstyle='-', color=GRAY, lw=.5, connectionstyle='arc3,rad=-0.3'))
    _legend = [('o', dict(mfc='white', mec=INK, mew=1.1), 'read'), ('o', dict(color=BLUE), 'erase'),
               ('s', dict(color=ORANGE), 'patch'), ('x', dict(color=INK, mew=1.4), 'cut attention')]
    for k, (m, kw, text) in enumerate(_legend):
        x0 = -.6 + k * 2.4
        ax.plot(x0, -len(ROWS) - .35, m, ms=4.5, **kw)
        ax.text(x0 + .35, -len(ROWS) - .35, text, fontsize=6, va='center', color=INK)
    ax.text(-.6, -len(ROWS) - 1.1, 'patch marks: subject OR last, one position per run', va='center', fontsize=6, color=MUTED)


def _toy(seed=0, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(2, size=n)
    cov = np.array([[2.4, 1.3], [1.3, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, size=n) + np.where(y[:, None] == 1, [.9, -.2], [-.9, .2])
    return X, y


def _erasure_panels(axes):
    from sklearn.linear_model import LogisticRegression
    from .erasure import fit_direction_ablation, fit_leace
    X, y = _toy()
    acc = lambda Z: LogisticRegression().fit(Z, y).score(Z, y)
    w = LogisticRegression().fit(X, y).coef_[0]
    versions = [('original', X), ('probe direction removed', fit_direction_ablation(X, w)(X)),
                ('LEACE', fit_leace(X, y)(X))]
    lim = np.quantile(np.abs(X), .995) * 1.1
    for k, (ax, (name, Z)) in enumerate(zip(axes, versions)):
        for label, c in [(0, SG), (1, PL)]:
            ax.scatter(*Z[y == label].T, s=4, color=c, alpha=.6, lw=0)
            ax.plot(*Z[y == label].mean(0), 'o', ms=6, mfc=c, mec=INK, mew=.8)
        if k == 0:
            u = w / np.linalg.norm(w) * lim * .55
            ax.annotate('', xy=u, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.4))
            ax.text(u[0] + lim * .08, u[1], 'probe\ndirection', color=ORANGE, fontsize=6, ha='left', va='center')
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim * .6, lim * .6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal'); ax.grid(False)
        ax.set_title(f'{name}\nin-sample probe: {acc(Z):.0%} (majority {max(y.mean(),1-y.mean()):.0%})', fontsize=7, fontweight='normal', loc='center')
    axes[1].text(0, -lim * .82, 'one direction removed;\nclass means still differ', ha='center', fontsize=6, color=MUTED)
    axes[2].text(0, -lim * .82, 'empirical class means coincide;\nresidual information not excluded', ha='center',
                 fontsize=6, color=MUTED)


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=.42)
    top = gs[0].subgridspec(1, 2, width_ratios=[1, 1.45], wspace=.05)
    _sentences(fig.add_subplot(top[0]))
    _tokens(fig.add_subplot(top[1]))
    axes = [fig.add_subplot(a) for a in gs[1].subgridspec(1, 3, wspace=.12)]
    _erasure_panels(axes)
    top = axes[0].get_position()
    fig.text(top.x0, top.y1 + .07, 'c  What each erasure removes (2-D illustration)', fontsize=8.5,
             fontweight='bold', color=INK)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'fig_setup.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    main()
