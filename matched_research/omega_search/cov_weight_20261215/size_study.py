"""Vary the vote support alone. Keep the agreement graph fixed at 13 neighbors."""
import sys
import numpy as np
from scipy.sparse import csr_matrix
from links import inputs,evaluate,HERE,fraction
from pool_check import neighbors
from nearest import CACHE
from coherence import agree,integer


def lists(x,old,b):
    path=CACHE/f'top39_{b}.npz'
    if path.exists():
        with np.load(path) as d:
            best=d['best']
            np.testing.assert_array_equal(d['base'],old)
    else:
        best=neighbors(x,k=39)
        differing=np.flatnonzero((np.sort(best[:,:13],axis=1)!=np.sort(old,axis=1)).any(1))
        for i in differing:
            from_old=np.isin(best[i],old[i])
            assert from_old.sum()==13
            dot=x[best[i]]@x[i]
            assert dot[from_old].min()+5e-6>=dot[~from_old].max()
            best[i]=np.r_[best[i,from_old],best[i,~from_old]]
        print(b,len(differing),'tied boundaries',flush=True)
        np.savez(path,best=best,base=old)
    assert best.shape==(len(x),39)
    assert not (best==np.arange(len(x))[:,None]).any() and np.all(np.diff(np.sort(best,axis=1),axis=1)>0)
    np.testing.assert_array_equal(np.sort(best[:,:13],axis=1),np.sort(old,axis=1))
    return best


def support(near,reciprocal):
    n,k=near.shape
    pairs=np.column_stack([np.arange(n),near])
    h=csr_matrix((np.ones(n*(k+1),bool),pairs.ravel(),np.arange(n+1)*(k+1)),shape=(n,n))
    h.sort_indices()
    return h.minimum(h.T).tocsr() if reciprocal else h


def transition(h):
    p=h.T.tocsr().astype(np.float32)
    p.data/=np.repeat(np.diff(p.indptr),np.diff(p.indptr))
    assert np.allclose(np.asarray(p.sum(1)).ravel(),1,atol=1e-5)
    return p


def run(b):
    meta=inputs(b)
    g,old,near,z=meta[5:9]
    a=agree(g,z)
    top=lists(meta[0],near,b)
    output={}
    for k in (13,0,3,39):
        for mutual in ((True,False) if k else (False,)):
            h=support(top[:,:k],mutual)
            kernel=integer(a@transition(h))
            order=fraction.lazy(kernel,np.array([],int),2000)
            if k==13:
                ctrl=np.load(HERE/f'links_{b}.npz')['mutual_source'] if mutual else old['cold_source']
                np.testing.assert_array_equal(order,ctrl)
            else:
                name='solo' if not k else ('reciprocal' if mutual else 'directed')+str(k)
                output[name]=order
            print(b,k,mutual,kernel.nnz,'selected',flush=True)
            del kernel
    evaluate(b,meta,'size',output)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
