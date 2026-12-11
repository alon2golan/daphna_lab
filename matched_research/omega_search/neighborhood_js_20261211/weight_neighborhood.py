"""Generalized Jensen-Shannon divergence of six distributions, in nats."""
import numpy as np
from scipy.special import kl_div


def weights(probabilities, nearest):
    p = np.asarray(probabilities,dtype=np.float64)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-12):
        raise ValueError("Invalid probability vectors")
    n=len(p)
    assert nearest.shape == (n,5)
    result=np.empty(n,dtype=np.float64)
    for lo in range(0,n,512):
        hi=min(lo+512,n)
        group=np.column_stack((np.arange(lo,hi),nearest[lo:hi]))
        values=p[group]
        mean=values.mean(axis=1,keepdims=True)
        # scipy's nonnegative scalar KL includes a linear term that vanishes
        # on summing over the six members; it supports the (0,0) limit.
        score=kl_div(values,mean).sum(axis=2).mean(axis=1)
        score[np.all(values==values[:,:1],axis=(1,2))]=0.0
        result[lo:hi]=score
    assert np.isfinite(result).all() and result.min()>=0 and result.max()<=np.log(6)+1e-12
    return result
