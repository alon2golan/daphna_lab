"""Exact frozen-neighborhood margin variation. Kernel ties use lower local row ID."""
import numpy as np


def nearest_five(kernel):
    n = len(kernel)
    if n < 6 or kernel.shape != (n,n):
        raise ValueError("A square kernel with at least six rows is needed")
    result = np.empty((n,5),dtype=np.int32)
    for start in range(0,n,64):
        stop = min(n,start+64)
        block = np.array(kernel[start:stop],copy=True)
        assert np.isfinite(block).all()
        block[np.arange(len(block)),np.arange(start,stop)] = -np.inf
        cutoff = np.partition(block,n-5,axis=1)[:,n-5]
        for i,(row,threshold) in enumerate(zip(block,cutoff)):
            higher = np.flatnonzero(row>threshold)
            equal = np.flatnonzero(row==threshold)
            ids = np.r_[higher,equal[:5-len(higher)]]
            neighbors = ids[np.lexsort((ids,-row[ids]))]
            assert len(neighbors)==5 and start+i not in neighbors
            assert (row[neighbors]>=threshold).all() and (len(higher)+len(equal)>=5)
            result[start+i] = neighbors
    return result


def uncertainty(logits, near):
    x = np.asarray(logits,dtype=np.float64)
    assert x.ndim==2 and x.shape[1]>=2 and near.shape==(len(x),5) and np.isfinite(x).all()
    top = np.argsort(-x,axis=1,kind="stable")[:,:2]
    a,b = top.T
    rows = np.arange(len(x))
    g = x[rows,a]-x[rows,b]
    differences = x[near,a[:,None]]-x[near,b[:,None]]-g[:,None]
    variance = np.mean(differences**2,axis=1)
    denominator = variance+g*g
    w = np.divide(variance,denominator,out=np.ones_like(g),where=denominator>0)
    assert np.all((w>=0)&(w<=1)) and np.all(w[g==0]==1)
    return w
