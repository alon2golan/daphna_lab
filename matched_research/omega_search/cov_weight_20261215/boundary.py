"""Finite differences of the current 1NN prediction, computed with observed labels alone."""
import numpy as np

RULES=('change','base','index','distance','excess')


def weight(rule,x,near,owner,observed,selected,radius):
    if rule in ('change','base','index'):
        v=owner if rule=='index' else observed[owner]
        flips=(v[near]!=v[:,None]).sum(axis=1)
        return flips+near.shape[1] if rule=='base' else flips
    assert rule in ('distance','excess')
    # Keep only one chunk of the features for per-target distances.
    d2=np.empty(len(x))
    for begin in range(0,len(x),1024):
        s=slice(begin,begin+1024)
        diff=x[s]-x[selected[owner[s]]]
        d2[s]=np.einsum('ij,ij->i',diff,diff,dtype=np.float64)
    if rule=='excess':
        d2=np.maximum(d2-radius**2,0)
    return np.rint(1e6*d2).astype(np.int64)
