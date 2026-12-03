"""Learn the marginal value of Gaussian coverage from purchased-pair agreement."""
import numpy as np


def nearest_purchased_pairs(pair_similarity):
    """Exclude each purchase itself; ties go to the earliest other purchase."""
    matrix = np.array(pair_similarity, dtype=float, copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
        raise ValueError("Need a square similarity matrix for at least two purchases")
    np.fill_diagonal(matrix, -np.inf)
    neighbor = matrix.argmax(axis=1)
    return matrix[np.arange(len(matrix)), neighbor], neighbor


def scale(similarity, low, high):
    if high == low:
        return np.full(np.shape(similarity), 0.5)
    return np.clip((similarity - low) / (high - low), 0, 1)


def fit(coordinate, agreement):
    """Monotone quadratic with an intercept and two nonnegative endpoint slopes."""
    x = np.asarray(coordinate, dtype=float)
    y = np.asarray(agreement, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or not len(x):
        raise ValueError("Need one agreement observation per purchased-pair coordinate")
    design = np.column_stack((x - 0.5*x*x, 0.5*x*x))
    centered = design - design.mean(axis=0)
    response = y - y.mean()
    slopes, _, _, _ = np.linalg.lstsq(centered, response, rcond=None)
    if np.any(slopes < 0):
        # A two-variable constrained least-squares solution lies on one of
        # these two axes when its unconstrained optimum is infeasible.
        choices = []
        for k in range(2):
            column = centered[:, k]
            norm = column @ column
            single = np.zeros(2)
            if norm > 0:
                single[k] = max(0, (column @ response) / norm)
            choices.append(single)
        slopes = min(choices, key=lambda v: np.sum((centered @ v - response)**2))
    intercept = float(y.mean() - design.mean(axis=0) @ slopes)
    return intercept, slopes


def weights(coordinate, slopes):
    left, right = slopes
    raw = (1-coordinate)*left + coordinate*right
    peak = raw.max()
    return raw/peak if peak > 1e-12 else np.ones_like(raw)
