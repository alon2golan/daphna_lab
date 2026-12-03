"""Pool-wide expected variance reduction for a linear probe, as a MaxHerding target weight."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


class PredictiveVariance:
    def __init__(self, features):
        self.features = np.asarray(features, dtype=np.float64)
        self.moment = self.features.T @ self.features / len(self.features)

    def weights(self, purchased):
        features = self.features
        chosen = features[purchased]
        precision = np.eye(features.shape[1]) + chosen.T @ chosen
        projected = cho_solve(cho_factor(precision, lower=True, check_finite=False),
                              features.T, check_finite=False).T
        leverage = np.einsum("ij,ij->i", features, projected)
        gain = np.einsum("ij,ij->i", projected @ self.moment, projected) / (1 + leverage)
        if np.any(gain < -1e-12) or not np.all(np.isfinite(gain)) or gain.max() <= 0:
            raise ValueError("Invalid predictive variance reduction")
        return np.maximum(0., gain)


def local_means(matrix, features, k=13):
    """Mean of k closest other points, with ties resolved by eligible index."""
    n = len(features)
    means = np.empty_like(features, dtype=np.float64)
    for start in range(0, n, 128):
        end = min(n, start + 128)
        values = np.array(matrix[start:end], copy=True)
        row = np.arange(end-start)
        values[row, start+row] = -np.inf
        # At the kth boundary include all strictly closer items, then lowest indexed ties.
        top = np.argpartition(values, -k, axis=1)[:, -k:]
        threshold = values[row[:, None], top].min(axis=1)
        for offset, cutoff in enumerate(threshold):
            better = np.flatnonzero(values[offset] > cutoff)
            ties = np.flatnonzero(values[offset] == cutoff)[:k-len(better)]
            means[start + offset] = features[np.r_[better, ties]].mean(axis=0, dtype=np.float64)
    return means
