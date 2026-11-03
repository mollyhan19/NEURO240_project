"""Linear probes + Hewitt & Liang control tasks (Person A, day 3).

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
from sklearn.preprocessing import StandardScaler

from .activations import DATASETS, acts_path, item_ids, load_acts

CS = [1e-3, 1e-2, 1e-1, 1.0]   # inverse L2 strength, on standardized activations


def fit(X, y, C):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000).fit(scaler.transform(X), y)
    return scaler, clf


def accuracy(probe, X, y):
    scaler, clf = probe
    return float((clf.predict(scaler.transform(X)) == y).mean()) if len(y) else np.nan


def raw_direction(probe):
    """Probe as (w, b) in raw activation space: logit = X @ w + b. Unit-norm w for ablation."""
    scaler, clf = probe
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - scaler.mean_ @ w
    return w, b


def selectivity_split(df, frac=0.25, seed=0):
    """Boolean mask of held-out items among train-noun items (random by item, shared vocabulary)."""
    rng = np.random.default_rng(seed)
    return rng.random(len(df)) < frac


def probe_layers(cfg, model_name, data, label="subject_number", control="control_label", seed=0):
    """Return (results DataFrame, directions dict {(pos, layer): (w, b)})."""
    data = data.set_index("item_id")
    tmpl = data.loc[item_ids(cfg, model_name, "template")]
    blimp = data.loc[item_ids(cfg, model_name, "blimp")]
    split = tmpl.split.to_numpy()
    y, yc = tmpl[label].to_numpy(int), tmpl[control].to_numpy(int)
    tr = split == "train"
    held = selectivity_split(tmpl[tr], seed=seed)
    cong = tmpl.congruent.to_numpy(dtype=float, na_value=np.nan)
    test = split == "test"

    rows, directions = [], {}
    n_layers = len(glob.glob(acts_path(cfg, model_name, "template", 0, "last").replace("layer00", "layer*")))
    for pos in DATASETS["template"]:
        for layer in range(n_layers):
            X = load_acts(cfg, model_name, "template", layer, pos)
            # 1. Generalization: choose C on val nouns
            val_acc = {C: accuracy(fit(X[tr], y[tr], C), X[split == "val"], y[split == "val"]) for C in CS}
            C = max(CS, key=lambda c: (val_acc[c], -c))          # ties -> stronger regularization
            probe = fit(X[tr], y[tr], C)
            directions[(pos, layer)] = raw_direction(probe)
            r = dict(model=model_name, label=label, pos=pos, layer=layer, C=C,
                     train_acc=accuracy(probe, X[tr], y[tr]), val_acc=val_acc[C],
                     test_acc=accuracy(probe, X[test], y[test]),
                     test_congruent_acc=accuracy(probe, X[test & (cong == 1)], y[test & (cong == 1)]),
                     test_incongruent_acc=accuracy(probe, X[test & (cong == 0)], y[test & (cong == 0)]),
                     test_control_acc=accuracy(fit(X[tr], yc[tr], C), X[test], yc[test]))
            if pos in DATASETS["blimp"]:
                Xb = load_acts(cfg, model_name, "blimp", layer, pos)
                r["blimp_acc"] = accuracy(probe, Xb, blimp[label].to_numpy(int))
            # 2. Selectivity: within-vocabulary item split of train nouns, same C
            Xs, ys, ycs = X[tr], y[tr], yc[tr]
            r["sel_real_acc"] = accuracy(fit(Xs[~held], ys[~held], C), Xs[held], ys[held])
            r["sel_control_acc"] = accuracy(fit(Xs[~held], ycs[~held], C), Xs[held], ycs[held])
            r["selectivity"] = r["sel_real_acc"] - r["sel_control_acc"]
            rows.append(r)
    return pd.DataFrame(rows), directions


def save_directions(path, directions):
    """npz with w_{pos} [n_layers, d_model] and b_{pos} [n_layers], raw activation space."""
    out = {}
    for pos in sorted({p for p, _ in directions}):
        layers = sorted(l for p, l in directions if p == pos)
        out[f"w_{pos}"] = np.stack([directions[(pos, l)][0] for l in layers]).astype(np.float32)
        out[f"b_{pos}"] = np.array([directions[(pos, l)][1] for l in layers], np.float32)
    np.savez(path, **out)
