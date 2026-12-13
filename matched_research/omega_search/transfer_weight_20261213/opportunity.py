"""What is the chance that a random future batch can improve this target?"""
from itertools import combinations
import sys
import numpy as np

KINDS=("miss","hit","adjusted")


def jobs():
    # The unmodified adjusted-margin controls for both Gaussians are archived.
    for kernel in ("max","release","pc"):
        for kind in KINDS:
            if kernel=="pc" or kind!="adjusted":
                yield "imagenet50","clean",kind+"_"+kernel


def miss_probability(counts,size,batch=100):
    """Probability of missing all k good centers in b distinct draws from N."""
    k=np.asarray(counts)
    assert np.issubdtype(k.dtype,np.integer) and 0<batch<=size
    assert (k>=0).all() and (k<=size).all()
    # M(k+1) / M(k) = (N-b-k)/(N-k). Avoid factorials and large binomials.
    x=np.arange(int(k.max(initial=0)),dtype=np.float64)
    table=np.r_[1.,np.cumprod(np.maximum(size-batch-x,0.)/(size-x))]
    return table[k]


def dense_counts(kernel,floor,n,block=256):
    """One row per candidate, one column per target. Exclude the labeled prefix."""
    import torch
    total=len(kernel)
    assert kernel.shape==(total,total) and floor.numel()==total and 0<n<total
    out=torch.zeros(total-n,dtype=torch.int64,device=kernel.device)
    threshold=floor.reshape(-1)[n:]
    for lo in range(n,total,block):
        out+=(kernel[lo:lo+block,n:]>threshold).sum(0)
    return out.cpu().numpy()


def sparse_counts(graph,floor,ids):
    """The original sparse selector stores every possible gain after batch 1."""
    assert graph.shape==(len(floor),len(floor)) and len(set(ids))==len(ids)
    assert not (graph[ids].data>floor[graph[ids].indices]).any()
    active=graph.data>floor[graph.indices]
    return np.bincount(graph.indices[active],minlength=len(floor))


def weigh(u,kind,k,size,batch=100):
    assert kind in KINDS and len(u)==len(k)
    miss=miss_probability(k,size,batch)
    factor=miss if kind=="miss" else (1.-miss if kind=="hit" else np.ones_like(u))
    w=u*factor
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1.+1.e-9
    possible=k>0
    assert possible.any()
    info=dict(remaining=int(size),batch=int(batch),improvable=int(possible.sum()),
              mean_count=float(k[possible].mean()),mean_miss=float(miss[possible].mean()),
              mean_adjusted=float(u[possible].mean()))
    return w,info


def check():
    import torch
    from scipy.sparse import csr_matrix
    for size in range(2,11):
        for b in range(1,size+1):
            choices=np.array(list(combinations(range(size),b)))
            k=np.arange(size+1)
            expected=np.array([(choices[:,0]>=i).mean() for i in k])
            np.testing.assert_allclose(miss_probability(k,size,b),expected,atol=1.e-13)
    rng=np.random.default_rng(4590)
    z=rng.normal(size=(29,2))
    d=((z[:,None]-z[None,:])**2).sum(2)
    for g in (np.exp(-d), (d<1).astype(float)):
        order=rng.permutation(len(g))
        for n in (1,5,16):
            ids=order[:n]
            c=g[ids].max(0)
            sub=g[np.ix_(order,order)]
            counts=dense_counts(torch.from_numpy(sub),torch.from_numpy(c[order][None,:]),n,5)
            sparse=sparse_counts(csr_matrix(np.where(g>g[order[0]],g,0)),c,ids)
            np.testing.assert_array_equal(counts,sparse[order[n:]])
            np.testing.assert_array_equal(sparse,(g[order[n:]]>c).sum(0))
            u=rng.random(len(g))
            result=[weigh(u,name,sparse,len(g)-n,6)[0] for name in KINDS]
            np.testing.assert_allclose(result[0]+result[1],u)
            np.testing.assert_array_equal(result[2],u)
    k=np.arange(35001)
    p=miss_probability(k,35000)
    assert p[0]==1 and np.isclose(p[1],34900/35000) and np.all(np.diff(p)<=0.) and p[-1]==0
    assert len(set(jobs()))==7


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for row in jobs():print(*row)
    else:
        from vote import run
        run(int(sys.argv[1]),group="opportunity")
