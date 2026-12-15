"""Target-only weights from a hypothetical uniform covering set of the same size."""
from pathlib import Path
import sys
import json
import numpy as np
from links import inputs,evaluate
import max_weight
from pilot import ABL,HERE,pick

NAMES=('share','miss','hit')
def weights(d,n,m,kind):
    p=np.asarray(d,dtype=float)/n
    if m==0 and kind in ("share","miss","hit"):return np.full(len(d),float(kind!="hit"))
    with np.errstate(divide='ignore'):
        q=np.log1p(-p)
    if kind=='share':return -np.expm1((m+1)*q)/((m+1)*p)
    if kind=='miss':return np.exp(m*q)
    if kind=='hit':return -np.expm1(m*q)
    if kind=='unit':return np.ones(len(d))
    raise ValueError(kind)

def select(g,kind,first,engine=None,limit=2000):
    d=np.diff(g.indptr)
    n=len(d)
    covered=np.zeros(n,bool)
    ids=first
    covered[g[first].indices]=True
    for b in range(len(first),limit,100):
        w=weights(d,n,b,kind)
        assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1.0000001
        if engine is None:
            scaled=np.maximum(1,np.rint(10**10*w).astype(np.int64))
            batch=pick(g,covered,scaled,count=min(100,limit-b))
        else:
            batch,gains=engine.query(w,batch=min(100,limit-b))
            assert gains.min()>0
        ids=np.r_[ids,batch]
    assert len(ids)==len(np.unique(ids))==limit
    return ids

def run(b):
    meta=inputs(b)
    g=meta[5]
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    parents={'pc':np.load(HERE/f'spread_{b}.npz')['plain'],
             'mh':np.load(ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]}
    np.testing.assert_array_equal(parents['mh'][:100],np.load(cache/'first.npy'))
    outputs={}
    for selector,base in parents.items():
        for kind in ('unit',*NAMES):
            engine=max_weight.Continuation(cache) if selector=='mh' else None
            seq=select(g,kind,base[:100],engine)
            if kind=='unit':np.testing.assert_array_equal(seq,base)
            else:outputs[f'{selector}_compete_{kind}']=seq
            print(b,selector,kind,'done',flush=True)
    evaluate(b,meta,'competition',outputs)
if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
