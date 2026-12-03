"""Repeated rival labels among distinct, overlapping pairs of purchased images."""
import numpy as np


def overlapping_pairs(graph, purchased):
    reached = graph[purchased].astype(np.int32)
    overlaps = (reached @ reached.T).tocoo()
    upper = overlaps.row < overlaps.col
    return overlaps.row[upper], overlaps.col[upper]


def count_pairs(left, right, labels, classes):
    a, b = labels[left], labels[right]
    disputed = a != b
    a, b = a[disputed], b[disputed]
    counts = np.bincount(np.r_[a*classes+b, b*classes+a],
                         minlength=classes**2).reshape(classes, classes)
    return counts, int(disputed.sum())


def repeat_probability(counts):
    """Pick a class proportionally to its dispute count, then two distinct disputes."""
    totals = counts.sum(axis=1)
    usable = totals >= 2
    if not np.any(usable):
        return 0.
    collisions = (counts[usable] * (counts[usable]-1)).sum(axis=1)
    return float((collisions / (totals[usable]-1)).sum() / totals[usable].sum())
