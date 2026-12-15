"""Tiny exact greedy comparisons and the noise-model identity."""
import numpy as np
from scipy.sparse import csr_matrix
from neighbor_radius import Neighborhood,peer_graph
from noise_transfer import estimate,probability

for c in [3,50,100]:
    for p in [.5,.8,1.]:
        np.testing.assert_allclose(probability(p*p+(1-p)**2/(c-1),c),p)
    assert probability(0,c)==1/c
x=np.array([[1.,0.],[.9,0.],[0.,1.],[0.,.9]])
assert estimate(x,np.array([0,0,1,1]),2)==1
assert estimate(x,np.array([0,1,0,1]),2)==.5

rng=np.random.default_rng(5)
for n in [12,31]:
    for rep in range(15):
        x=rng.standard_normal((n,10)).astype(np.float32)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        dense=np.einsum('ij,kj->ik',x,x,optimize=False)
        near=np.argsort(-dense,axis=1)[:,1:4]
        g=peer_graph(near)
        if rep%2:
            g=g.maximum(csr_matrix(dense>.42))
        mask=g.toarray()
        assert np.all(mask[near,np.arange(n)[:,None]])
        h=Neighborhood(x,g)
        ids=rng.permutation(n)[:3]
        bound=dense[ids].max(axis=0)
        w=rng.integers(0,9,n) if rep else np.zeros(n,np.int64)
        gain=mask&(dense>bound[None,:])
        def check(degree,weight,covered,batch):
            delta=gain@np.where(covered,0,weight)
            delta[ids]=-1
            delta[batch]=-1
            np.testing.assert_array_equal(degree,delta)
        batch=h.choose(bound,ids,w,n-3,check)
        assert len(set(batch)|set(ids))==n
print('Reliability identity, directed incidence, fallback and 30 dense greedy replays passed.')
