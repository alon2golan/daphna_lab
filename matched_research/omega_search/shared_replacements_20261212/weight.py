"""Co-improvement probability for a uniformly drawn replacement candidate."""
import numpy as np
from scipy import sparse


def score(edges,covered,selected,neighbors,independent=False):
    active=edges.copy()
    active.data=(active.data>covered[active.indices]).astype(np.uint8)
    active.eliminate_zeros()
    assert active[selected].nnz==0
    targets=active.T.tocsr()
    targets.sort_indices()
    size=np.diff(targets.indptr)
    if independent:
        value=size[neighbors].mean(1)/(edges.shape[0]-len(selected))
        value[size==0]=0
    else:
        hits=np.zeros(len(size),dtype=np.int64)
        for peers in neighbors.T:
            common=targets.multiply(targets[peers])
            hits+=np.asarray(common.sum(axis=1,dtype=np.int64)).ravel()
        value=np.divide(hits,neighbors.shape[1]*size.astype(float),
                        out=np.zeros(len(size)),where=size>0)
    assert np.isfinite(value).all() and value.min()>=0 and value.max()<=1+1e-12
    if not value.any():
        value.fill(1)
    return value


def check():
    rng=np.random.default_rng(678)
    for n in (8,19):
        for binary in (True,False):
            features=rng.normal(size=(n,3))
            dist=((features[:,None]-features[None,:])**2).sum(2)
            matrix=(dist<3.).astype(float) if binary else np.exp(-dist/3)
            neighbors=np.argsort(dist+np.eye(n)*1e10,axis=1)[:,:3]
            for chosen in [[0],[0,2],[0,2,3]]:
                cover=matrix[chosen].max(0)
                sets=[set(np.flatnonzero(matrix[:,j]>cover[j])) for j in range(n)]
                for ind in (True,False):
                    expected=np.array([np.mean([len(sets[t])/(n-len(chosen)) if ind else len(sets[j]&sets[t])/len(sets[j])
                        for t in neighbors[j]]) if sets[j] else 0. for j in range(n)])
                    if not expected.any():
                        expected.fill(1)
                    np.testing.assert_allclose(score(sparse.csr_matrix(matrix),cover,chosen,neighbors,ind),expected,
                                               atol=1e-14,rtol=0)


if __name__=="__main__":
    check()
