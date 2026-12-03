"""Let agreement above chance divide coverage mass between geometry and U-Herding."""
import numpy as np


def trust(observed, neighbor):
    observed = np.asarray(observed)
    m = len(observed)
    if m < 2 or len(neighbor)!=m or np.any(neighbor==np.arange(m)):
        raise ValueError("Need a distinct other purchase for each purchased image")
    agreement = float(np.mean(observed==observed[neighbor]))
    _, counts = np.unique(observed,return_counts=True)
    chance = float(counts @ (counts-1))/(m*(m-1))
    fraction = max(0.,(agreement-chance)/(1-chance)) if chance<1 else 0.
    return fraction, agreement, chance


def mix(hard, margin, fraction):
    def unit_mass(values):
        values=np.asarray(values,dtype=float)
        if values.ndim!=1 or not np.isfinite(values).all() or np.any(values<0):
            raise ValueError("Expected nonnegative finite target priorities")
        mean = values.mean()
        return values/mean if mean>0 else np.ones_like(values)
    if not 0<=fraction<=1 or np.shape(hard)!=np.shape(margin):
        raise ValueError("Invalid mixture or target vectors")
    return (1-fraction)*unit_mass(hard)+fraction*unit_mass(margin)
