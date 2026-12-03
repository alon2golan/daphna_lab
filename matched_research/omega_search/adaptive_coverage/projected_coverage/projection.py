"""Fit one Gaussian gain coefficient per target to the hard coverage gain."""
import numpy as np


def target_weights(coverage, open_targets, targets, values, edge_targets, edge_values):
    size = len(coverage)
    numerator = np.bincount(
        edge_targets,
        weights=np.maximum(np.subtract(edge_values, coverage[edge_targets], dtype=np.float64), 0),
        minlength=size,
    )
    numerator[~open_targets] = 0
    denominator = np.zeros(size)
    for start in range(0, len(targets), 1_000_000):
        stop = start + 1_000_000
        cols = targets[start:stop]
        gain = np.subtract(values[start:stop], coverage[cols], dtype=np.float64)
        np.maximum(gain, 0, out=gain)
        denominator += np.bincount(cols, weights=gain * gain, minlength=size)
    result = np.divide(numerator, denominator, out=np.zeros(size), where=denominator > 0)
    return result if np.any(result) else np.ones(size)
