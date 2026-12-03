"""Exact annotation-draw moments of a linear score on fixed training images."""
import numpy as np


def symmetric(counts, true_labels, rate, full_size):
    """Exactly floor(rate*N) uniform flips, with uniform alternative classes."""
    n, classes = counts.shape
    unchanged = counts[np.arange(n), true_labels]
    mean_flip = (counts.sum(axis=1)-unchanged)/(classes-1)
    second = ((counts*counts).sum(axis=1)-unchanged**2)/(classes-1)
    direction = mean_flip-unchanged
    f = int(rate*full_size)/full_size
    mean = unchanged.sum()+f*direction.sum()
    # All labels outside the union of purchased rows have zero coefficients.
    variance = f*(second-mean_flip**2).sum()
    variance += f*(1-f)*(full_size*(direction@direction)-direction.sum()**2)/(full_size-1)
    return float(mean), float(np.sqrt(max(0.,variance)))


def independent(counts, true_labels, transition):
    """Sample each training annotation independently from its transition row."""
    probabilities = transition[true_labels]
    means = (counts*probabilities).sum(axis=1)
    variance = ((counts*counts*probabilities).sum(axis=1)-means**2).sum()
    return float(means.sum()), float(np.sqrt(max(0.,variance)))
