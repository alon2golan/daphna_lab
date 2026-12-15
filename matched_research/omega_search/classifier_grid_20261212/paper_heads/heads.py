"""Frozen-feature versions of the three distinct inductive decision rules."""
import numpy as np


def unit(a):
    length = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(length <= 0):
        raise ValueError("Zero length feature")
    return a / length


def centroids(x, inv, counts):
    total = np.zeros((len(counts), x.shape[1]), dtype=np.float64)
    np.add.at(total, inv, x)
    return total / counts[:, None]


def euclidean(x, query, inv, counts):
    means = centroids(x, inv, counts)
    return (2 * (query @ means.T) - (means**2).sum(axis=1)).argmax(axis=1)


class Task:
    """Diagonalize the support covariance once for all class-specific inverses."""
    def __init__(self, x, query):
        self.x = x.astype(np.float64)
        mean = self.x.mean(axis=0)
        xc = self.x - mean
        self.e, axes = np.linalg.eigh(xc.T @ xc / max(len(x)-1, 1))
        self.s = xc @ axes
        self.t = (query - mean) @ axes
        self.ones = axes.sum(axis=0)

    def distances(self, inv, counts):
        # For n examples: Q = I + task/(n+1) + n/(n+1) * class_cov.
        # Woodbury on the last term avoids a d x d solve per class.
        means = centroids(self.s, inv, counts)
        sizes, group = np.unique(counts, return_inverse=True)
        base = 1 / (1 + self.e[None, :] / (sizes[:, None] + 1))
        coef = base[group] * means
        dist = ((self.t**2) @ base.T)[:, group] - 2 * (self.t @ coef.T)
        dist += (coef * means).sum(axis=1)
        factors, offsets = [], []
        for c, n in enumerate(counts):
            if n == 1:
                # Released estimate_cov gives a scalar for a single row, broadcast
                # across ALL entries of the matrix (not just its diagonal).
                residual = self.ones[None, :] * self.x[inv == c].std(ddof=1)
            else:
                residual = (self.s[inv == c] - means[c]) / np.sqrt(n - 1)
            r = residual * np.sqrt(n / (n + 1))
            u = r * base[group[c]]
            chol = np.linalg.cholesky(np.eye(n) + r @ u.T)
            f = np.linalg.solve(chol, u)
            factors.append(f)
            offsets.append(f @ means[c])
        correction = self.t @ np.vstack(factors).T
        correction -= np.concatenate(offsets)
        correction **= 2
        dist -= np.add.reduceat(correction, np.r_[0, counts.cumsum()[:-1]], axis=1)
        return dist


def classify(task, y, raw_query, simple_support, simple_query):
    labels, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    proto = euclidean(task.x, raw_query, inv, counts)
    simple = euclidean(simple_support, simple_query, inv, counts)
    cnaps = task.distances(inv, counts).argmin(axis=1)
    return dict(protonet=labels[proto], simpleshot=labels[simple], cnaps=labels[cnaps])
