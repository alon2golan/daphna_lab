"""Normalize expected useful similarity increments in the exact sparse continuation."""
import numpy as np


def sparse_weights(state, risk):
    if risk.shape != state.coverage.shape:
        raise ValueError("Missing target risk")
    n = len(risk)
    count = np.zeros(n, dtype=np.int64)
    gain = np.zeros(n)
    for start in range(0, len(state.values), 1_000_000):
        sl = slice(start, start + 1_000_000)
        target = state.columns[sl]
        delta = state.values[sl] - state.coverage[target]
        positive = delta > 0
        ids = target[positive]
        count += np.bincount(ids, minlength=n)
        gain += np.bincount(ids, weights=delta[positive], minlength=n)
    omega = np.divide(risk * count, gain, out=np.zeros(n), where=gain > 0)
    return omega if omega.any() else np.ones(n)
