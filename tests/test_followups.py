"""CPU tests for last-token follow-ups; no model download."""
import numpy as np
import torch

from src.interventions import fit_edit
from src.run_followups import NormMatched, data_direction


def toy(n=200, d=8, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(2, size=n)
    X = rng.standard_normal((n, d)) + 2 * y[:, None] * np.eye(d)[0]
    return X, y


def test_norm_matched_size_and_direction():
    X, y = toy()
    leace = fit_edit(X, y, 'leace')
    u = np.random.default_rng(1).standard_normal(X.shape[1]); u /= np.linalg.norm(u)
    edit = NormMatched(leace, u, X.mean(0))
    E = edit.numpy(X)
    delta = E - X
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), np.linalg.norm(leace.numpy(X) - X, axis=1), rtol=1e-5, atol=1e-6)
    # Every edit lies along u (rank one) and moves the projection toward the mean.
    np.testing.assert_allclose(np.abs(delta @ u), np.linalg.norm(delta, axis=1), rtol=1e-5, atol=1e-6)
    proj = (X - X.mean(0)) @ u
    assert np.all(np.sign(delta @ u)[np.abs(proj) > 1e-9] == -np.sign(proj[np.abs(proj) > 1e-9]))
    # Torch path keeps dtype and shape.
    h = torch.tensor(X, dtype=torch.float32)
    assert edit(h).dtype == torch.float32 and edit(h).shape == h.shape


def test_data_direction_same_class_and_deterministic():
    X, y = toy()
    a, b = data_direction(X, y, 3), data_direction(X, y, 3)
    np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(3)
    label = rng.integers(2)
    i, j = rng.choice(np.flatnonzero(y == label), size=2, replace=False)
    assert y[i] == y[j]
    np.testing.assert_allclose(a, X[i] - X[j])


def test_block_pairs_only_cuts_later_queries():
    from src.run_followups import block_pairs
    spans = [dict(subj=[2], attr=[5], det=[1], last=5),   # "BOS The dog next to the cabinets"
             dict(subj=[2], attr=[], det=[1], last=2)]    # simple item: subject is the last token
    last = block_pairs('last', 'subj')(spans, 6)
    assert last[0, 5, 2] and last.sum() == 1               # only last -> subject, item 0
    after = block_pairs('after', 'subj')(spans, 6)
    assert after[0, 3:6, 2].all() and after[0].sum() == 3 and not after[1].any()
    det = block_pairs('after', 'det')(spans, 6)
    assert det[0, 2:6, 1].all() and det[1, 2, 1] and det.sum() == 5
