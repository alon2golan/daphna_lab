"""Conditional bootstrap instability of the current nearest acquired annotation."""
import numpy as np


def rank_probabilities(m):
    """P(nearest bootstrap representative has the given backup rank)."""
    if m < 2:
        raise ValueError("At least two anchors are required")
    survival = (np.arange(m - 1, -1, -1, dtype=float) / (m - 1)) ** m
    return -np.diff(survival)


def target_weights(similarity, acquired, observed, method):
    m = len(acquired)
    n = similarity.shape[0]
    if m < 2:
        return np.ones(n)
    if method not in ("bootstrap", "second"):
        raise ValueError(method)
    ordered_rows = similarity[acquired]
    probability = rank_probabilities(m)
    omega = np.empty(n)
    for start in range(0, n, 512):
        group = slice(start, start + 512)
        ranking = np.argsort(-ordered_rows[:, group], axis=0, kind="stable")
        labels = observed[ranking]
        differs = labels[1:] != labels[:1]
        risk = probability @ differs if method == "bootstrap" else differs[0]
        omega[group] = 1.0 + risk
    return omega
