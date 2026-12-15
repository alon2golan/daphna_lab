"""Direct definition, tie handling, and greedy choices against a dense implementation."""
import numpy as np
from scipy.sparse import csr_matrix
import ranks


def test():
    rng=np.random.default_rng(12)
    n=155
    a=rng.integers(0,8,(n,n))
    sim=(a+a.T)/16.
    np.fill_diagonal(sim,1.)
    sim[0,1:]=sim[1:,0]=0.
    g=csr_matrix(sim>.73)
    mask=g.toarray()
    edges=sim[mask]
    p,net=ranks.prepare(g,edges)
    d=np.zeros((n,n))
    for i,j in zip(*np.where(mask)):
        d[i,j]=(sim[mask[:,j],j]<=sim[i,j]).mean()
    np.testing.assert_allclose(p.toarray(),d)
    np.testing.assert_allclose(net,(d-d.T).sum(axis=1)/mask.sum(axis=1),atol=1e-12)
    assert net[0]==0
    first=rng.permutation(n)[:100]
    for name,k in zip(ranks.BALL,[mask*(1+net),mask*(1-net),d,d+mask,mask*np.exp(2*sim-2)],strict=True):
        k=np.rint(k*ranks.SCALE).astype(np.int64)
        picked=list(first)
        for _ in range(25):
            scores=np.maximum(k-k[picked].max(0),0).sum(1)
            scores[picked]=-1
            picked.append(int(scores.argmax()))
        np.testing.assert_array_equal(ranks.order(name,None,g,edges,first,(p,net),125),picked)
    print('Local ranks and all five sparse ball rules match dense enumeration.')


if __name__=='__main__':test()
