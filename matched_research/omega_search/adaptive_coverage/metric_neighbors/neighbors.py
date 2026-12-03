"""Pick exactly the requested number of nearest other images, breaking ties by row."""
import numpy as np


def nearest_other(scores, count, self_row):
    if count < 0 or count >= len(scores):
        raise ValueError("Invalid neighbor count")
    if count == 0:
        return np.empty(0, dtype=np.int32)
    scores[self_row] = -np.inf
    threshold = np.partition(scores, len(scores)-count)[-count]
    higher = np.flatnonzero(scores > threshold)
    equal = np.flatnonzero(scores == threshold)
    selected = np.r_[higher, equal[:count-len(higher)]]
    if len(selected) != count or (selected == self_row).any():
        raise ValueError("Invalid nearest-neighbor identities")
    return selected.astype(np.int32)
