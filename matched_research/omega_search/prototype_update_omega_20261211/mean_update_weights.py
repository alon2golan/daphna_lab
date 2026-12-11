"""Conditional expected squared update of the matrix of empirical class means."""
import numpy as np


def weights(unit, selected, observed, probabilities, count_only=False):
    p = np.asarray(probabilities)
    if not np.isfinite(p).all() or p.min() < 0 or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Expected one calibrated probability vector per target")
    n = np.bincount(observed, minlength=p.shape[1]).astype(np.float64)
    inverse = (1 + n) ** -2
    if count_only:
        return p @ inverse
    means = np.zeros((len(n), unit.shape[1]), dtype=np.float64)
    np.add.at(means, observed, unit[selected])
    means /= np.maximum(n, 1)[:, None]
    mu2 = np.einsum("ij,ij->i", means, means)
    omega = np.empty(len(p))
    for lo in range(0, len(p), 256):
        sl = slice(lo, lo + 256)
        z = np.asarray(unit[sl], dtype=np.float64)
        dist = np.einsum("ij,ij->i", z, z)[:, None] + mu2 - 2 * (z @ means.T)
        omega[sl] = np.sum(p[sl] * np.maximum(dist, 0) * inverse, axis=1)
    return omega
