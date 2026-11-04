"""Forward-pass erasure at the last prefix token.

Layer 0 = embeddings; layer L = raw output of block L - 1. Prefix-only
forwards, right padding, train-fitted affine edits, same coordinates as erasure.py.
"""
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from concept_erasure import LeaceEraser

from .activations import get_blocks
from .erasure import random_direction
from .scoring import encode_prefix


class AffineEdit:
    """x -> x - ((x - mean) @ right) @ left.T, stored in CPU float64.

    Double precision matches cached erasure fitting; MPS evaluates the low-rank
    map in float32 because MPS does not support float64. Outputs keep input dtype.
    """

    def __init__(self, mean, right, left):
        self.mean = torch.as_tensor(mean, dtype=torch.float64).cpu()
        self.right = torch.as_tensor(right, dtype=torch.float64).cpu()
        self.left = torch.as_tensor(left, dtype=torch.float64).cpu()

    def __call__(self, h):
        dtype = torch.float32 if h.device.type == "mps" else torch.float64
        mu, right, left = [a.to(device=h.device, dtype=dtype)
                           for a in (self.mean, self.right, self.left)]
        x = h.to(dtype)
        return (x - ((x - mu) @ right) @ left.T).to(h.dtype)

    def numpy(self, X):
        return self(torch.as_tensor(X, dtype=torch.float64)).float().numpy()

    def save(self, path):
        np.savez(path, mean=self.mean.numpy(), right=self.right.numpy(), left=self.left.numpy())

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z['mean'], z['right'], z['left'])


def fit_edit(X_train, y_train, method, direction=None, seed=0):
    """Fit on train rows only. Directions are already in raw activation space."""
    X = np.asarray(X_train, dtype=np.float64)
    if not np.isfinite(X).all() or len(X) != len(y_train):
        raise ValueError("Invalid training activations or labels")
    if method == "leace":
        eraser = LeaceEraser.fit(torch.from_numpy(X),
                                 torch.as_tensor(y_train, dtype=torch.float64)[:, None])
        return AffineEdit(eraser.bias, eraser.proj_right.T, eraser.proj_left)
    if method == "random_dir":
        direction = random_direction(X.shape[1], seed)
    elif method != "probe_dir":
        raise ValueError(f"Unknown erasure: {method}")
    u = np.asarray(direction, dtype=np.float64)
    if u.shape != (X.shape[1],) or not np.isfinite(u).all() or np.linalg.norm(u) == 0:
        raise ValueError("Direction must be a finite nonzero vector in raw activation space")
    u = u / np.linalg.norm(u)
    return AffineEdit(X.mean(0), u[:, None], u[:, None])


@contextmanager
def intervene(model, layer, edit):
    """Edit only each row's last real token; remove both hooks even on failure.

    Statistics are in forward-call order. Call only on BOS + prefix sequences,
    never prefix + continuation or incremental generation.
    """
    blocks = get_blocks(model)
    if not 0 <= layer <= len(blocks):
        raise ValueError(f"Layer must be in 0..{len(blocks)}")
    module = model.get_input_embeddings() if layer == 0 else blocks[layer - 1]
    state = {"edit_l2": [], "relative_edit_l2": []}

    def before(mod, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None or mask.ndim != 2 or not torch.all(mask.sum(1) > 0):
            raise ValueError("A nonempty 2D attention mask is required")
        if torch.any(mask[:, 1:] > mask[:, :-1]):
            raise ValueError("Use right padding")
        state["last"] = mask.sum(1).long() - 1

    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        rows = torch.arange(h.shape[0], device=h.device)
        cols = state["last"].to(h.device)
        original = h[rows, cols]
        erased = edit(original)
        if erased.shape != original.shape or erased.dtype != h.dtype or erased.device != h.device:
            raise ValueError("Edit changed shape, dtype or device")
        if not torch.isfinite(erased).all():
            raise ValueError("Nonfinite edited activation")
        delta = (erased.float() - original.float()).norm(dim=1)
        state["edit_l2"].extend(delta.detach().cpu().tolist())
        state["relative_edit_l2"].extend((delta / original.float().norm(dim=1).clamp_min(1e-12)).detach().cpu().tolist())
        h = h.clone()
        h[rows, cols] = erased
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handles = []
    try:
        handles.append(model.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(module.register_forward_hook(hook))
        yield state
    finally:
        for handle in reversed(handles):
            handle.remove()


@torch.no_grad()
def score_templates(model, tok, df, batch_size=64):
    """Per-item good-minus-bad logits; asserts single-token target words."""
    dev = next(model.parameters()).device
    scores = []
    for start in range(0, len(df), batch_size):
        b = df.iloc[start:start + batch_size]
        seqs = [encode_prefix(tok, p) for p in b.prefix]
        ids = torch.full((len(b), max(map(len, seqs))), tok.eos_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(seqs):
            ids[j, :len(seq)] = torch.tensor(seq, device=dev)
            mask[j, :len(seq)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        rows = torch.arange(len(b), device=dev)
        last = logits[rows, mask.sum(1) - 1].float()
        words = [[tok.encode(" " + w, add_special_tokens=False) for w in b[c]]
                 for c in ("good_word", "bad_word")]
        if any(len(w) != 1 for group in words for w in group):
            raise ValueError("Template scorer requires single-token target words")
        good, bad = [torch.tensor([w[0] for w in group], device=dev) for group in words]
        scores.extend((last[rows, good] - last[rows, bad]).cpu().tolist())
    result = df[["item_id", "subject_lemma", "condition", "congruent", "subject_number"]].copy()
    result["logit_diff"] = scores
    result["correct"] = result.logit_diff > 0
    if not np.isfinite(result.logit_diff).all():
        raise ValueError("Nonfinite behavioral scores")
    return result.reset_index(drop=True)


def align_templates(data, ids):
    """Validate cache IDs before joining labels; preserve cache order."""
    template = data[data.source == "template"]
    if not template.item_id.is_unique or len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate item IDs")
    if set(ids) != set(template.item_id):
        raise ValueError("Cache IDs do not match the template dataset")
    return template.set_index("item_id").loc[ids].reset_index()


def reprobe(X, df):
    """Fresh linear probe using the fit/accuracy functions and validation C grid in probing.py.

    No within-train selectivity here: eraser fitting has already used train labels.
    """
    from .probing import CS, accuracy, fit
    tr, va, te = [df.split.to_numpy() == s for s in ("train", "val", "test")]
    y = df.subject_number.to_numpy(int)
    vals = {C: accuracy(fit(X[tr], y[tr], C), X[va], y[va]) for C in CS}
    C = max(CS, key=lambda c: (vals[c], -c))
    probe = fit(X[tr], y[tr], C)
    return dict(C=C, train_acc=accuracy(probe, X[tr], y[tr]), val_acc=vals[C],
                test_acc=accuracy(probe, X[te], y[te]))
