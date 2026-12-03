"""Deterministic 40k subsets and an indexed view of the original RBF matrix."""
import numpy as np


class Submatrix:
    def __init__(self, matrix, ids):
        self.matrix = matrix
        self.ids = ids
        self.shape = (len(ids), len(ids))
        self.dtype = matrix.dtype

    def __getitem__(self, key):
        selected = self.ids[key]
        if np.ndim(selected) == 0:
            return self.matrix[selected, self.ids]
        return self.matrix[np.ix_(selected, self.ids)]


def split(seed, n):
    return np.sort(np.random.default_rng(seed).choice(n, 40000, replace=False))
