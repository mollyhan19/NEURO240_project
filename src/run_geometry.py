"""H1: geometry of the subject-number direction across positions and layers (docs/plan.md).

Questions:
  1. Is the subject token's number direction (layers 1-6) the same as the last token's (7-12)?
  2. After last-token LEACE at layer 7, is the number direction that reappears downstream the
     original one?

Directions, all in raw residual coordinates and fit on train items only:
  logistic  saved probe weights (results/probe_directions_pythia-160m.npz). Standardization
            rescales them by 1/sd per dimension, so a few low-variance dims can dominate.
  meandiff  plural-minus-singular class-mean difference. No rescaling; the reference geometry.
Comparisons:
  cosine    between unit directions. Null: meandiff directions with permuted train labels.
  transfer  AUC on held-out test nouns of the score X_B @ w_A, where w_A is fit at
            (position A, layer A) and X_B are activations at (position B, layer B).
            Threshold-free, so offsets between layers do not matter.

Run: python -m src.run_geometry [static|recovery|plot|all]. Outputs: results/mechanism/geometry/.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import load_config
from .data import load_data
from .plots import AQUA, BLUE, GRAY, INK, LINE, MUTED, ORANGE, _layers

OUT = Path('results/mechanism/geometry')
CAUSAL = Path('results/interventions')
REVISION = '50f5173d932e8e61f858120bcb800b97af589f46'
POSITIONS = ('subj', 'last')
N_LAYERS = 13
N_PERM = 200


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def meandiff(X, y):
    X = np.asarray(X, np.float64)
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def auc(X, y, w):
    return float(roc_auc_score(y, np.asarray(X, np.float64) @ np.asarray(w, np.float64)))


def keys():
    return [(p, L) for p in POSITIONS for L in range(N_LAYERS)]


def _context():
    from .activations import item_ids, load_acts
    from .interventions import align_templates
    cfg = load_config()
    tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, cfg['model'], 'template'))
    split = tmpl.split.to_numpy()
    acts = {(p, L): load_acts(cfg, cfg['model'], 'template', L, p) for p, L in keys()}
    return cfg, tmpl, split, tmpl.subject_number.to_numpy(int), acts


def _long(matrix, name):
    ks = keys()
    return pd.DataFrame([dict(pos_a=a[0], layer_a=a[1], pos_b=b[0], layer_b=b[1], **{name: matrix[i, j]})
                         for i, a in enumerate(ks) for j, b in enumerate(ks)])


def static(output=OUT):
    """Cosine and cross-decoding transfer for all 26 x 26 (position, layer) pairs."""
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    _, tmpl, split, y, acts = _context()
    tr, te = split == 'train', split == 'test'
    probe = np.load('results/probe_directions_pythia-160m.npz')
    dirs = {'logistic': {(p, L): probe[f'w_{p}'][L].astype(np.float64) for p, L in keys()},
            'meandiff': {k: meandiff(acts[k][tr], y[tr]) for k in keys()}}
    ks = keys()
    frames = []
    for kind, d in dirs.items():
        U = unit(np.stack([d[k] for k in ks]))
        cos = _long(U @ U.T, 'cosine')
        T = np.array([[auc(acts[b][te], y[te], d[a]) for b in ks] for a in ks])
        frames.append(cos.merge(_long(T, 'transfer_auc')).assign(direction=kind))
    pairs = pd.concat(frames, ignore_index=True)
    # Per-pair null for meandiff cosine: permute train labels (one permutation shared by every
    # key, as the real labels are), cosine between the resulting directions. Same-item
    # activations at two keys share context, so random-label directions are themselves
    # correlated, and by different amounts per pair: a pooled null would be misleading.
    rng = np.random.default_rng(0)
    null = np.stack([unit(np.stack([meandiff(acts[k][tr], yp) for k in ks])) @
                     unit(np.stack([meandiff(acts[k][tr], yp) for k in ks])).T
                     for yp in (rng.permutation(y[tr]) for _ in range(N_PERM))])
    q95 = np.quantile(np.abs(null), .95, axis=0)
    nulls = _long(q95, 'null_abs_cosine_q95').merge(_long(null.mean(0), 'null_cosine_mean'))
    pairs = pairs.merge(nulls.assign(direction='meandiff'), how='left')
    meta = dict(n_train=int(tr.sum()), n_test=int(te.sum()), n_perm=N_PERM,
                random_direction_sd=float(1 / np.sqrt(acts[ks[0]].shape[1])))
    np.savez(out / 'meandiff_directions.npz', **{f'{p}': np.stack([dirs['meandiff'][(p, L)] for L in range(N_LAYERS)])
                                                 for p in POSITIONS})
    pairs.to_csv(out / 'direction_pairs.csv', index=False)
    (out / 'static_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return pairs, meta


def recovery(output=OUT, erase_layer=7, batch_size=64):
    """Rerun the model with the causal run's last-token LEACE at erase_layer; compare the
    number direction that reappears at later layers with the original directions."""
    from huggingface_hub import snapshot_download
    from .activations import extract
    from .interventions import AffineEdit, intervene, reprobe
    from .probing import CS, accuracy, fit, raw_direction
    from .scoring import load_model
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    cfg, tmpl, split, y, acts = _context()
    tr, va, te = [split == s for s in ('train', 'val', 'test')]
    probe = np.load('results/probe_directions_pythia-160m.npz')
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    # Sanity: clean extraction reproduces the cache used everywhere else.
    clean = extract(model, tok, tmpl, ['last'], batch_size)['last']
    cache_err = max(float(np.abs(clean[L] - acts[('last', L)]).max()) for L in range(N_LAYERS))
    edit = AffineEdit.load(CAUSAL / 'erasers' / f'layer{erase_layer:02d}_leace_seed0.npz')
    with intervene(model, erase_layer, edit):
        erased = extract(model, tok, tmpl, ['last'], batch_size)['last']
    rows = []
    for L in range(erase_layer, N_LAYERS):
        X = erased[L].astype(np.float64)
        vals = {C: accuracy(fit(X[tr], y[tr], C), X[va], y[va]) for C in CS}
        C = max(CS, key=lambda c: (vals[c], -c))
        w_rec = raw_direction(fit(X[tr], y[tr], C))[0]
        md_rec = meandiff(X[tr], y[tr])
        md_last = meandiff(acts[('last', L)][tr], y[tr])
        md_subj = meandiff(acts[('subj', L)][tr], y[tr])
        row = dict(erase_layer=erase_layer, layer=L, C=C, fresh_probe_test_acc=accuracy(fit(X[tr], y[tr], C), X[te], y[te]),
                   # Do the original (clean-run) readouts still work on the erased run?
                   orig_logistic_auc_on_erased=auc(X[te], y[te], probe['w_last'][L]),
                   orig_meandiff_auc_on_erased=auc(X[te], y[te], md_last),
                   subj_meandiff_auc_on_erased=auc(X[te], y[te], md_subj),
                   # Does the recovered readout work on the clean run?
                   rec_logistic_auc_on_clean=auc(acts[('last', L)][te], y[te], w_rec),
                   rec_meandiff_auc_on_clean=auc(acts[('last', L)][te], y[te], md_rec),
                   cos_logistic_rec_vs_orig_last=float(unit(w_rec) @ unit(probe['w_last'][L])),
                   cos_meandiff_rec_vs_orig_last=float(unit(md_rec) @ unit(md_last)),
                   cos_meandiff_rec_vs_subj=float(unit(md_rec) @ unit(md_subj)),
                   meandiff_norm_ratio_rec_vs_orig=float(np.linalg.norm(md_rec) / np.linalg.norm(md_last)))
        rows.append(row)
    rec = pd.DataFrame(rows)
    rec.to_csv(out / f'recovery_layer{erase_layer:02d}.csv', index=False)
    meta = dict(erase_layer=erase_layer, revision=REVISION, clean_vs_cache_max_abs=cache_err,
                device=str(next(model.parameters()).device), eraser=f'layer{erase_layer:02d}_leace_seed0.npz',
                finished=time.strftime('%Y-%m-%d %H:%M'))
    (out / f'recovery_layer{erase_layer:02d}_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return rec, meta


def _block(pairs, kind, value, pos_a, pos_b):
    p = pairs[(pairs.direction == kind) & (pairs.pos_a == pos_a) & (pairs.pos_b == pos_b)]
    return p.pivot(index='layer_a', columns='layer_b', values=value).to_numpy()


def _heat(fig, ax, M, title, vmin, vmax, label, ylabel):
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap='RdBu_r', origin='lower')
    ax.set_xticks(range(0, N_LAYERS, 2)); ax.set_yticks(range(0, N_LAYERS, 2))
    ax.set_xlabel('last-token layer'); ax.set_ylabel(ylabel)
    ax.add_patch(plt.Rectangle((6.5, .5), 5, 6, fill=False, ec=INK, lw=1.2))   # subj 1-6 x last 7-11
    ax.grid(False); ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=.8, label=label)


def plot(output=OUT, erase_layer=7):
    """Figure 1: subject-token directions vs last-token directions/activations (13 x 13 blocks).
    Figure 2: same-layer summary and the direction that reappears after erasure."""
    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(out / 'direction_pairs.csv')
    cos = _block(pairs, 'meandiff', 'cosine', 'subj', 'last')
    excess = cos - _block(pairs, 'meandiff', 'null_abs_cosine_q95', 'subj', 'last')
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), constrained_layout=True)
    _heat(fig, axes[0], cos, 'a  cosine', -1, 1, 'cosine', 'subject-token layer')
    _heat(fig, axes[1], excess, 'b  cosine above permutation null', -.5, .5, 'cosine − null q95', 'subject-token layer')
    _heat(fig, axes[2], _block(pairs, 'meandiff', 'transfer_auc', 'subj', 'last'),
          'c  subject direction read on last token', 0, 1, 'test AUC', 'subject-direction layer')
    fig.text(0, -.1, 'Mean-difference number directions fit on train nouns; AUC on held-out test nouns. Null: 95th percentile '
             'of |cosine| over 200 shared label permutations, per cell. Box: subject layers 1–6 × last-token layers 7–11. '
             'Layer 12 mean differences are dominated by high-norm dimensions.', color=MUTED, fontsize=6.5)
    for ext in ('png', 'pdf'):
        fig.savefig(out / 'figures' / f'fig_direction_geometry.{ext}')
    plt.close(fig)

    md = pairs[pairs.direction == 'meandiff']
    same = md[(md.pos_a == 'subj') & (md.pos_b == 'last') & (md.layer_a == md.layer_b)].sort_values('layer_a')
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(same.layer_a, same.cosine, color=INK, label='mean-diff cosine, subject vs last', **LINE)
    ax.plot(same.layer_a, same.null_abs_cosine_q95, color=MUTED, lw=.9, ls=':', label='permutation null (q95)')
    ax.plot(same.layer_a, same.transfer_auc, color=AQUA, label='subject mean-diff transfer AUC', **LINE)
    _layers(ax); ax.set_ylim(0, 1.02); ax.set_title('a  subject vs last token, same layer')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=1)
    ax = axes[1]
    path = out / f'recovery_layer{erase_layer:02d}.csv'
    if path.exists():
        rec = pd.read_csv(path)
        later = rec[rec.layer > erase_layer]      # immediate post-erasure mean difference is tiny; its direction is unstable
        ax.plot(rec.layer, rec.fresh_probe_test_acc, color=INK, label='fresh probe accuracy', **LINE)
        ax.plot(rec.layer, rec.orig_meandiff_auc_on_erased, color=BLUE, label='clean mean-diff direction, AUC', **LINE)
        ax.plot(later.layer, later.cos_meandiff_rec_vs_orig_last, color=ORANGE, label='mean-diff cos(recovered, clean)', **LINE)
        ax.plot(later.layer, later.meandiff_norm_ratio_rec_vs_orig, color=GRAY, label='mean-diff norm, erased / clean', **LINE)
        ax.set_xticks(range(erase_layer, N_LAYERS)); ax.set_xlabel('layer'); ax.set_ylim(0, 1.02)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2)
    ax.set_title(f'b  last token after layer-{erase_layer} LEACE')
    for axis in axes:axis.axvspan(11.6,12.4,color=MUTED,alpha=.08,zorder=0)
    fig.text(0,-.18,'Geometry curves describe class-mean differences, not logistic weights. Shading marks layer 12, where mean-difference geometry is sensitive.',color=MUTED,fontsize=6)
    for ext in ('png', 'pdf'):
        fig.savefig(out / 'figures' / f'fig_direction_summary.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['static', 'recovery', 'plot', 'all'])
    ap.add_argument('--erase-layer', type=int, default=7)
    a = ap.parse_args()
    if a.task in ('static', 'all'):
        print(json.dumps(static()[1], indent=2))
    if a.task in ('recovery', 'all'):
        rec, meta = recovery(erase_layer=a.erase_layer)
        print(rec.round(3).to_string()); print(json.dumps(meta, indent=2))
    if a.task in ('plot', 'all'):
        plot(erase_layer=a.erase_layer)
