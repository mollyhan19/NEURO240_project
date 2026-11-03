"""Concept erasers on cached activations, shared by re-probing (A) and interventions (B).

Each `fit_*` returns a function mapping activations [N, d] -> erased activations [N, d].
All erasers are fit on `train` items only and keep the train mean (affine), like LEACE.
"""
import numpy as np
import torch
from concept_erasure import LeaceEraser


def fit_leace(X, y):
    """LEACE (Belrose et al. 2023): removes all linearly available information about y."""
    eraser = LeaceEraser.fit(torch.tensor(X, dtype=torch.float64),
                             torch.tensor(y, dtype=torch.float64)[:, None])
    return lambda A: eraser(torch.tensor(A, dtype=torch.float64)).numpy().astype(np.float32)


def fit_direction_ablation(X, u):
    """Project out one direction u about the train mean: x - ((x - mu) . u) u."""
    u = np.asarray(u, np.float64); u = u / np.linalg.norm(u)
    mu = X.mean(0, dtype=np.float64)
    return lambda A: (A - np.outer((A - mu) @ u, u)).astype(np.float32)


def random_direction(d, seed):
    return np.random.default_rng(seed).standard_normal(d)
