"""Direction helpers used by the H1 geometry analysis."""
import numpy as np

from src.erasure import fit_leace
from src.run_geometry import auc, meandiff, unit


def test_meandiff_and_auc_recover_planted_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(2, size=400)
    u = unit(rng.standard_normal(32))
    X = rng.standard_normal((400, 32)) + 3 * np.outer(2 * y - 1, u)
    assert unit(meandiff(X, y)) @ u > .95
    assert auc(X, y, u) > .95 and auc(X, y, -u) < .05


def test_leace_zeroes_train_class_mean_gap():
    """Recovery code reports gap ratio 0 at the erased layer; this is why."""
    rng = np.random.default_rng(1)
    y = rng.integers(2, size=300)
    X = (rng.standard_normal((300, 16)) + np.outer(y, np.ones(16))).astype(np.float32)
    assert np.linalg.norm(meandiff(fit_leace(X, y)(X), y)) < 1e-4
