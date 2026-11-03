"""Linear probes + Hewitt & Liang control tasks (Person A, day 3) and re-probing after erasure (day 4).

Two evaluations per (layer, position):
  1. Generalization: fit on `train` subject nouns, pick C on `val` nouns, score on unseen `test`
     nouns (overall / congruent / incongruent) and on BLiMP (`last` only).
  2. Selectivity: control labels are random *per word type*, so they are only learnable for words
     seen in training. Our test nouns are unseen, so control accuracy on `test` is ~0.5 by
     construction. Selectivity therefore uses a random item split *within* the train nouns
     (shared vocabulary), with the same C for the real and control probes.
"""
import glob
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .activations import DATASETS, acts_path, item_ids, load_acts
from .erasure import fit_direction_ablation, fit_leace, random_direction

CS = [1e-3, 1e-2, 1e-1, 1.0]   # inverse L2 strength, on standardized activations


def fit(X, y, C):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000).fit(scaler.transform(X), y)
    return scaler, clf


def accuracy(probe, X, y):
    scaler, clf = probe
    return float((clf.predict(scaler.transform(X)) == y).mean()) if len(y) else np.nan


def raw_direction(probe):
    """Probe as (w, b) in raw activation space: logit = X @ w + b."""
    scaler, clf = probe
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - scaler.mean_ @ w
    return w, b


def mlp_accuracy(X, y, tr, te, seeds=3):
    """Nonlinear check: one-hidden-layer MLP, mean test accuracy over seeds."""
    scaler = StandardScaler().fit(X[tr])
    accs = [(MLPClassifier((256,), alpha=1e-2, max_iter=500, early_stopping=True, random_state=s)
             .fit(scaler.transform(X[tr]), y[tr]).predict(scaler.transform(X[te])) == y[te]).mean()
            for s in range(seeds)]
    return float(np.mean(accs))


def selectivity_split(df, frac=0.25, seed=0):
    """Boolean mask of held-out items among train-noun items (random by item, shared vocabulary)."""
    rng = np.random.default_rng(seed)
    return rng.random(len(df)) < frac


def probe_context(cfg, model_name, data, label, control, seed):
    """Labels and masks shared by every layer, rows aligned with the activation cache."""
    data = data.set_index("item_id")
    tmpl = data.loc[item_ids(cfg, model_name, "template")]
    split = tmpl.split.to_numpy()
    tr = split == "train"
    n_layers = len(glob.glob(acts_path(cfg, model_name, "template", 0, "last").replace("layer00", "layer*")))
    return dict(model=model_name, label=label, n_layers=n_layers, split=split, tr=tr,
                y=tmpl[label].to_numpy(int), yc=tmpl[control].to_numpy(int),
                y_blimp=data.loc[item_ids(cfg, model_name, "blimp"), label].to_numpy(int),
                cong=tmpl.congruent.to_numpy(dtype=float, na_value=np.nan),
                held=selectivity_split(tmpl[tr], seed=seed))


def score_layer(ctx, X, Xb=None):
    """Fit and score one probe. X: template acts [N, d]; Xb: BLiMP acts or None. Returns (row, probe)."""
    split, tr, y, yc, cong = ctx["split"], ctx["tr"], ctx["y"], ctx["yc"], ctx["cong"]
    test, val = split == "test", split == "val"
    # 1. Generalization: choose C on val nouns
    val_acc = {C: accuracy(fit(X[tr], y[tr], C), X[val], y[val]) for C in CS}
    C = max(CS, key=lambda c: (val_acc[c], -c))          # ties -> stronger regularization
    probe = fit(X[tr], y[tr], C)
    r = dict(model=ctx["model"], label=ctx["label"], C=C,
             train_acc=accuracy(probe, X[tr], y[tr]), val_acc=val_acc[C],
             test_acc=accuracy(probe, X[test], y[test]),
             test_congruent_acc=accuracy(probe, X[test & (cong == 1)], y[test & (cong == 1)]),
             test_incongruent_acc=accuracy(probe, X[test & (cong == 0)], y[test & (cong == 0)]),
             test_control_acc=accuracy(fit(X[tr], yc[tr], C), X[test], yc[test]))
    if Xb is not None:
        r["blimp_acc"] = accuracy(probe, Xb, ctx["y_blimp"])
    # 2. Selectivity: within-vocabulary item split of train nouns, same C
    held, Xs, ys, ycs = ctx["held"], X[tr], y[tr], yc[tr]
    r["sel_real_acc"] = accuracy(fit(Xs[~held], ys[~held], C), Xs[held], ys[held])
    r["sel_control_acc"] = accuracy(fit(Xs[~held], ycs[~held], C), Xs[held], ycs[held])
    r["selectivity"] = r["sel_real_acc"] - r["sel_control_acc"]
    return r, probe


def _load(cfg, ctx, layer, pos):
    X = load_acts(cfg, ctx["model"], "template", layer, pos)
    Xb = load_acts(cfg, ctx["model"], "blimp", layer, pos) if pos in DATASETS["blimp"] else None
    return X, Xb


def probe_layers(cfg, model_name, data, label="subject_number", control="control_label", seed=0):
    """Return (results DataFrame, directions dict {(pos, layer): (w, b)})."""
    ctx = probe_context(cfg, model_name, data, label, control, seed)
    rows, directions = [], {}
    for pos in DATASETS["template"]:
        for layer in range(ctx["n_layers"]):
            r, probe = score_layer(ctx, *_load(cfg, ctx, layer, pos))
            directions[(pos, layer)] = raw_direction(probe)
            rows.append({"model": r["model"], "label": r["label"], "pos": pos, "layer": layer, **r})
    return pd.DataFrame(rows), directions


def reprobe_after_erasure(cfg, model_name, data, directions, label="subject_number",
                          control="control_label", n_random=5, seed=0):
    """Erase at each (pos, layer), then fit a *fresh* probe (C re-chosen on val) on erased acts.
    Erasers are fit on train items and applied to all items (incl. BLiMP). `none` = no erasure.
    At `last`, `mlp_test_acc` checks for nonlinear information LEACE leaves behind.
    directions: {pos: [n_layers, d]} probe weights, e.g. from probe_directions_{model}.npz."""
    ctx = probe_context(cfg, model_name, data, label, control, seed)
    tr, y, rows = ctx["tr"], ctx["y"], []
    for pos in DATASETS["template"]:
        for layer in range(ctx["n_layers"]):
            X, Xb = _load(cfg, ctx, layer, pos)
            erasers = [("none", 0, lambda A: A), ("leace", 0, fit_leace(X[tr], y[tr])),
                       ("probe_dir", 0, fit_direction_ablation(X[tr], directions[pos][layer]))]
            erasers += [("random_dir", s, fit_direction_ablation(X[tr], random_direction(X.shape[1], s)))
                        for s in range(n_random)]
            for method, s, erase in erasers:
                Xe = erase(X)
                r, _ = score_layer(ctx, Xe, None if Xb is None else erase(Xb))
                if pos == "last" and method in ("none", "leace"):   # LEACE is linear-only: check MLP
                    r["mlp_test_acc"] = mlp_accuracy(Xe, y, tr, ctx["split"] == "test")
                rows.append({"model": r["model"], "label": r["label"], "pos": pos, "layer": layer,
                             "erasure": method, "seed": s, **r})
    df = pd.DataFrame(rows)
    keys = ["model", "label", "pos", "layer", "erasure"]
    return df.groupby(keys, sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()


def save_directions(path, directions):
    """npz with w_{pos} [n_layers, d_model] and b_{pos} [n_layers], raw activation space."""
    out = {}
    for pos in sorted({p for p, _ in directions}):
        layers = sorted(l for p, l in directions if p == pos)
        out[f"w_{pos}"] = np.stack([directions[(pos, l)][0] for l in layers]).astype(np.float32)
        out[f"b_{pos}"] = np.array([directions[(pos, l)][1] for l in layers], np.float32)
    np.savez(path, **out)


def load_directions(path):
    """{pos: [n_layers, d_model]} probe weights in raw activation space (from save_directions)."""
    z = np.load(path)
    return {k[2:]: z[k] for k in z.files if k.startswith("w_")}
