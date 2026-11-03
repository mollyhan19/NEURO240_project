"""Day 5 figures: decodability, selectivity, re-probing after erasure, causal effect vs. layer.

Colors follow the entity across every panel (validated categorical slots 1-3 + neutrals):
unaltered `last` = ink, `subj` = aqua, LEACE = blue, probe direction = orange, random = gray.
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#0b0b0b", "#8a8984", "#e6e5e0"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
STYLE = {"none": dict(color=INK, label="no erasure"),
         "random_dir": dict(color=GRAY, label="random direction (floor)"),
         "probe_dir": dict(color=ORANGE, label="probe direction"),
         "leace": dict(color=BLUE, label="LEACE")}
LINE = dict(lw=1.5, marker="o", ms=4, mec="white", mew=0.8)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "sans-serif",
})


def causal_effect(causal, dataset="template_test", condition=None, congruent=None):
    """1 - mean(LD_erased) / mean(LD_none), ratio of n-weighted means (agreed metric).
    Returns DataFrame [layer, erasure, seed, effect]."""
    c = causal[causal.dataset == dataset]
    if condition is not None:
        c = c[c.condition == condition]
    if congruent is not None:
        c = c[c.congruent.astype(str) == str(congruent)]
    g = (c.assign(w=c.n * c.mean_logit_diff)
          .groupby(["layer", "erasure", "seed"]).agg(w=("w", "sum"), n=("n", "sum")).reset_index())
    g["ld"] = g.w / g.n
    base = g[g.erasure == "none"].groupby("layer").ld.mean()
    g["effect"] = 1 - g.ld / g.layer.map(base).fillna(base.mean())
    return g[g.erasure != "none"][["layer", "erasure", "seed", "effect"]]


def _layers(ax, n_layers=13):
    ax.set_xticks(range(0, n_layers, 2)); ax.set_xlim(-0.4, n_layers - 0.6); ax.set_xlabel("layer")


def _chance(ax, y=0.5, label=True):
    ax.axhline(y, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=0)
    if label:
        ax.text(12.4, y + 0.012, "chance", color=MUTED, fontsize=6.5, ha="right", va="bottom")


def panel_decodability(ax, probe):
    last, subj = probe[probe.pos == "last"], probe[probe.pos == "subj"]
    ax.plot(subj.layer, subj.test_acc, color=AQUA, label="subject token, test", **LINE)
    ax.plot(last.layer, last.test_acc, color=INK, label="last token, test (unseen nouns)", **LINE)
    ax.plot(last.layer, last.blimp_acc, color=INK, ls="--", label="last token, BLiMP (OOD)",
            **{**LINE, "mfc": "white", "mec": INK})
    _chance(ax); _layers(ax); ax.set_ylim(0.3, 1.03)              # room for the legend below chance
    ax.set_ylabel("probe accuracy"); ax.set_title("a  Decodability of subject number")
    ax.legend(loc="lower right")


def panel_selectivity(ax, probe):
    for pos, color, label in [("subj", AQUA, "subject token"), ("last", INK, "last token")]:
        d = probe[probe.pos == pos]
        ax.plot(d.layer, d.selectivity, color=color, label=label, **LINE)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    _layers(ax); ax.set_ylim(-0.05, 0.4)
    ax.set_ylabel("selectivity (real − control acc)"); ax.set_title("b  Selectivity (Hewitt & Liang control task)")
    ax.legend(loc="upper left")


def panel_reprobe(ax, reprobe):
    d = reprobe[reprobe.pos == "last"]
    for e in ["none", "random_dir", "probe_dir", "leace"]:
        r = d[d.erasure == e]
        ax.plot(r.layer, r.test_acc, **{**LINE, **STYLE[e], "label": STYLE[e]["label"].replace(" (floor)", "")})
    r = d[d.erasure == "leace"]
    ax.plot(r.layer, r.mlp_test_acc, color=BLUE, ls="--", label="LEACE (MLP probe)",
            **{**LINE, "mfc": "white", "mec": BLUE})
    _chance(ax, label=False); _layers(ax); ax.set_ylim(0.4, 1.03)
    ax.set_ylabel("re-probe test accuracy (linear unless noted)")
    ax.set_title("c  Decodability after erasure (last token)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47))
    ax.text(12.4, 0.515, "LEACE = chance", color=BLUE, fontsize=6.5, ha="right", va="bottom")


def panel_causal(ax, causal, preview=False):
    if causal is None:
        ax.text(0.5, 0.5, "awaiting results/causal_results.csv", transform=ax.transAxes,
                ha="center", va="center", color=MUTED)
    else:
        eff = causal_effect(causal)
        rnd = eff[eff.erasure == "random_dir"].groupby("layer").effect
        lo, hi, mean = rnd.min(), rnd.max(), rnd.mean()
        ax.fill_between(lo.index, lo, hi, color=GRAY, alpha=0.3, lw=0)
        ax.plot(mean.index, mean, **{**LINE, **STYLE["random_dir"]})
        for e in ["probe_dir", "leace"]:
            r = eff[eff.erasure == e].groupby("layer").effect.mean()
            ax.plot(r.index, r, **{**LINE, **STYLE[e]})
        inc = causal_effect(causal, condition="rc", congruent=False)
        r = inc[inc.erasure == "leace"].groupby("layer").effect.mean()
        ax.plot(r.index, r, color=BLUE, ls="--", label="LEACE, incongruent rc only",
                **{**LINE, "mfc": "white", "mec": BLUE})
        ax.legend(loc="upper left")
        if preview:
            ax.text(0.97, 0.22, "PREVIEW", transform=ax.transAxes, ha="right", va="center",
                    color=ORANGE, fontsize=9, fontweight="bold")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    _layers(ax)
    ax.set_ylabel("fraction of logit diff removed"); ax.set_title("d  Causal effect of erasure (test templates)")


def figure_main(probe, reprobe, causal=None, preview=False):
    """2x2 figure: (a) decodability, (b) selectivity, (c) re-probe after erasure, (d) causal effect."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True)
    panel_decodability(axes[0, 0], probe)
    panel_selectivity(axes[0, 1], probe)
    panel_reprobe(axes[1, 0], reprobe)
    panel_causal(axes[1, 1], causal, preview=preview)
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    return fig


def save(fig, path_stem):
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
