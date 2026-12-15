"""Locally ranked coverage and a common target vote for MaxHerding or ProbCover."""
import json
import numpy as np
from scipy.sparse import csr_matrix

from fraction import lazy

SCALE=1_000_000
BALL=('pc_rank_central','pc_rank_edge','pc_rank_pure','pc_rank_mix','pc_rank_rbf')
FULL=('mh_rank_central','mh_rank_edge')


def prepare(g,similarities):
    assert g.has_canonical_format and (g!=g.T).nnz==0
    sizes=np.diff(g.indptr)
    assert sizes.min()>0 and len(similarities)==g.nnz
    # A row initially holds a fixed target. Count all entries with less than
    # or equal cosine similarity, preserving ties without pooling targets.
    ranks=np.empty(g.nnz,np.float64)
    for lo,hi in zip(g.indptr[:-1],g.indptr[1:]):
        v=similarities[lo:hi]
        ranks[lo:hi]=np.searchsorted(np.sort(v),v,side='right')/len(v)
    p=csr_matrix((ranks,g.indices,g.indptr),shape=g.shape).T.tocsr()
    net=(np.asarray(p.sum(1)).ravel()-np.asarray(p.sum(0)).ravel())/sizes
    assert np.abs(net).max()<=1 and np.allclose(sizes@net,0,atol=1e-6)
    return p,net


def order(name,bank,g,similarities,parent,parts,limit=2000):
    p,net=parts
    first=parent[:100]
    if name.endswith(('_central','_edge')):
        weight=1+net if name.endswith('_central') else 1-net
        if name in FULL:
            from max_weight import CACHE,HASHES,Continuation
            cache=CACHE/bank
            assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==HASHES[bank]
            np.testing.assert_array_equal(np.load(cache/'first.npy'), first)
            greedy=Continuation(cache)
            batches=[greedy.query(weight)[0] for _ in range(100,limit,100)]
            return np.concatenate([first,*batches])
        # Same binary radius as the parent. Quantize once for deterministic ties.
        k=g.multiply(weight).tocsr()
    elif name=='pc_rank_pure':
        k=p.copy()
    elif name=='pc_rank_mix':
        k=p+g
    elif name=='pc_rank_rbf':
        k=csr_matrix((np.exp(-np.maximum(0.,2.-2.*similarities.astype(float))),
                      g.indices,g.indptr),shape=g.shape)
    else:
        raise ValueError(name)
    k.data=np.rint(k.data*SCALE).astype(np.int32)
    return lazy(k,first,limit)
