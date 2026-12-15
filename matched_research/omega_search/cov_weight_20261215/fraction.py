"""Two ways to use the fraction of a local neighborhood represented by one labeled image."""
from heapq import heapify, heappop, heappush
import numpy as np
from scipy.sparse import csr_matrix

NAMES=('pc_fraction_residual','pc_fraction_unseen','pc_fraction_incoming',
       'pc_fraction_soft','pc_fraction_both','pc_fraction_mean')


def support(g,near):
    n,k=near.shape
    pairs=np.column_stack([np.arange(n),near])
    h=csr_matrix((np.ones(n*(k+1),np.int16),pairs.ravel(),np.arange(n+1)*(k+1)),shape=(n,n))
    assert h.nnz==n*(k+1)
    count=(g @ h.T).tocsr()
    count.sort_indices()
    assert count.max()<=k+1
    return h,count


def lazy(kernel, first, limit):
    """Exact greedy for a fixed nonnegative integer affinity, including all ties."""
    n=kernel.shape[0]
    covered=np.zeros(n,dtype=np.result_type(kernel.dtype,np.int32))
    def entries(i):
        s=slice(*kernel.indptr[i:i+2])
        return kernel.indices[s],kernel.data[s]
    def gain(i):
        ids,values=entries(i)
        return int(np.maximum(0,values-covered[ids]).sum())
    def take(i):
        ids,values=entries(i)
        covered[ids]=np.maximum(covered[ids],values)
    out=list(first)
    for i in first: take(i)
    active=np.ones(n,bool)
    active[first]=False
    initial=np.asarray(kernel.sum(axis=1)).ravel()
    heap=[(-int(initial[i]),int(i),-1) for i in np.flatnonzero(active)]
    heapify(heap)
    for step in range(len(first),limit):
        while True:
            bound,i,stamp=heappop(heap)
            if step==stamp:break
            score=gain(i)
            assert 0<=score<=-bound
            heappush(heap,(-score,i,step))
        take(i)
        out.append(i)
    return np.array(out)


STABLE = ('pc_fraction_candidate','pc_fraction_inside','pc_fraction_sides',
          'pc_fraction_joint','pc_fraction_dense','pc_fraction_rare')


def stable_kernel(name,g,q,m):
    # q = A H.T, and the symmetric A implies q.T = H A.
    if name=='pc_fraction_candidate':
        k=q.T
    elif name=='pc_fraction_inside':
        k=q.T.multiply(g)
    elif name=='pc_fraction_sides':
        k=q+q.T
    elif name=='pc_fraction_joint':
        k=q.multiply(q.T)
    elif name in ('pc_fraction_dense','pc_fraction_rare'):
        w=q.diagonal().astype(np.int32)
        if name=='pc_fraction_rare':
            w=m+1-w
        assert w.min()>=1 and w.max()<=m
        k=g.multiply(w)
    else:
        raise ValueError(name)
    return k.tocsr()


def order(name,g,near,first,matrices,limit=2000):
    from pilot import pick
    m=near.shape[1]+1
    h,q=matrices
    if name in STABLE:
        return lazy(stable_kernel(name,g,q,m),first,limit)
    if name=='pc_fraction_out':
        return lazy((g @ h).tocsr(),first,limit)
    if name in ('pc_fraction_conserve','pc_fraction_walk','pc_fraction_balanced'):
        # Distribute each covered image's one vote across nearby targets.
        if name=='pc_fraction_walk':
            spread=g.astype(np.float32)
        else:
            spread=h.T.tocsr().astype(np.float32)
        if name=='pc_fraction_balanced':
            for _ in range(12):
                spread.data/=np.repeat(np.asarray(spread.sum(1)).ravel(),np.diff(spread.indptr))
                spread.data/=np.asarray(spread.sum(0)).ravel()[spread.indices]
        spread.data/=np.repeat(np.asarray(spread.sum(1)).ravel(),np.diff(spread.indptr))
        k=(g @ spread).tocsr()
        k.data=np.rint(k.data*100000).astype(np.int32)
        return lazy(k,first,limit)
    if name in ('pc_fraction_mean','pc_fraction_soft','pc_fraction_both'):
        if name=='pc_fraction_both':
            k=q.multiply(g)
        elif name=='pc_fraction_mean':
            k=q+g.astype(np.int16)*m
        else:
            k=q
        return lazy(k.tocsr(),first,limit)
    out=first.copy()
    covered=np.zeros(len(near),dtype=bool)
    covered[g[first].indices]=True
    support_best=np.zeros(len(near),dtype=np.int64)
    for b in range(len(first),limit,100):
        if name=='pc_fraction_residual':
            for i in out[-100:]:
                s=slice(*q.indptr[i:i+2])
                j=q.indices[s]
                support_best[j]=np.maximum(support_best[j],q.data[s])
            omega=m-support_best
        elif name=='pc_fraction_unseen':
            omega=h@(~covered).astype(np.int64)
        elif name=='pc_fraction_incoming':
            omega=h.T@(~covered).astype(np.int64)
        else:
            raise ValueError(name)
        batch=pick(g,covered,omega)
        out=np.r_[out,batch]
    return out
