"""Expected agreement improvement as a target weight on strictly closer edges."""
import numpy as np


def score(name, votes, owner, classes):
    n, k = votes.shape
    counts = np.zeros((n, classes), dtype=np.int16)
    rows = np.arange(n)
    np.add.at(counts, (rows[:, None], votes), 1)
    correct = counts[rows, owner].astype(np.int64)
    if name == 'pc_every_mode':
        return counts.max(axis=1) - correct
    matches = np.square(counts, dtype=np.int64).sum(axis=1)
    if name == 'pc_every_distinct':
        return np.maximum(0, matches - k - (k - 1)*correct)
    if name == 'pc_every_expected':
        return np.maximum(0, matches - k*correct)
    raise ValueError(name)
