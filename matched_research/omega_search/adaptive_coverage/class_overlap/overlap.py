"""Common probability mass on open radius edges with matched confidence controls."""
import numpy as np


def support_weights(probabilities, source, target, open_targets):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or p.min() < 0:
        raise ValueError("Expected finite, nonnegative class probabilities")
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0)
    sorted_p = np.sort(p, axis=1)
    use = open_targets[target]
    left, right = source[use], target[use]
    aligned = np.zeros(len(p))
    confidence = np.zeros(len(p))
    for start in range(0, len(left), 4096):
        a = left[start:start+4096]
        b = right[start:start+4096]
        shared = np.minimum(p[a], p[b]).sum(axis=1)
        sorted_shared = np.minimum(sorted_p[a], sorted_p[b]).sum(axis=1)
        aligned += np.bincount(a, weights=shared, minlength=len(p))
        confidence += np.bincount(a, weights=sorted_shared, minlength=len(p))
    count = np.bincount(left, minlength=len(p))
    if np.any(aligned > confidence + 1e-8) or np.any(confidence > count + 1e-8):
        raise ValueError("Common class mass exceeded its confidence-only or geometric bound")
    if not open_targets.any():
        return np.ones(len(p)), np.ones(len(p))
    return aligned, confidence
