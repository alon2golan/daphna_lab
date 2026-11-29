"""Whiten partly along directions that vary within unlabeled neighborhoods."""
import numpy as np


def local_residuals(train, neighbors):
    residuals = np.empty_like(train)
    for start in range(0, len(train), 512):
        block = slice(start, start + 512)
        residuals[block] = train[block] - train[neighbors[block]].mean(axis=1)
    return residuals


def transform(train, test, neighbors=None):
    residuals = train if neighbors is None else local_residuals(train, neighbors)
    residuals = residuals.astype(np.float64)
    residuals -= residuals.mean(axis=0)
    covariance = residuals.T @ residuals / len(residuals)
    eig, vec = np.linalg.eigh(covariance)
    floor = eig.mean() * 1e-6
    if not floor > 0:
        raise ValueError("Degenerate covariance")
    matrix = (vec * np.maximum(eig, floor) ** -0.25) @ vec.T
    mean = train.mean(axis=0, dtype=np.float64)
    centered = train - mean
    mapped = centered @ matrix
    gain = np.sqrt(np.sum(centered**2) / np.sum(mapped**2))
    return ((mapped * gain + mean).astype(np.float32),
            (((test - mean) @ matrix) * gain + mean).astype(np.float32))
