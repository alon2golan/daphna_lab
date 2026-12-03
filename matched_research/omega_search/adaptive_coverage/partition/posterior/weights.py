"""Posterior categorical uncertainty and its expected one-observation reduction."""
import numpy as np

METHODS = ('posterior_variance','posterior_reduction','count_variance','count_reduction')


def posterior_weights(groups, acquired, observed, method, classes=100):
    if method not in METHODS:
        raise ValueError(method)
    n_groups=int(groups.max())+1
    counts=np.bincount(groups[acquired], minlength=n_groups)
    scale=counts+2.
    if method.endswith('reduction'):
        scale=scale**2
    if method.startswith('count'):
        return (1./scale)[groups]
    cell=classes*groups[acquired]+observed
    hist=np.bincount(cell, minlength=classes*n_groups).reshape(n_groups,classes)
    p=(hist+1./classes)/(counts[:,None]+1)
    return ((1-np.sum(p*p,axis=1))/scale)[groups]
