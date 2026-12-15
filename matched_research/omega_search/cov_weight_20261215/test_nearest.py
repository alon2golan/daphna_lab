from nearest import greedy,build
import numpy as np
from scipy.sparse import csr_matrix
rng=np.random.default_rng(731)
for trial in range(12):
    n=82
    x=(rng.integers(0,5,(n,22)) if trial%2 else rng.normal(size=(n,22))).astype(np.float32)
    sim=x@x.T
    first=rng.permutation(n)[:6]
    k=rng.integers(0,10,(n,n))*(rng.random((n,n))<.3)
    ids,history,trace=greedy(csr_matrix(k),build(x,first),first,46,True)
    chosen=list(first)
    for r,row in enumerate(trace):
        owner=ids[:len(chosen)][sim[:,chosen].argmax(1)]
        idx=np.arange(n)
        scores=np.where(sim.T>sim[idx,owner],k-k[owner,idx],0).sum(1)
        scores[chosen]=np.iinfo(np.int64).min
        np.testing.assert_array_equal(row,scores)
        assert scores.max()==history[r] and scores.argmax()==ids[len(chosen)]
        chosen.append(scores.argmax())
print('Every signed score matched dense reassignment, with ties and negative gains.')
a=(sim>np.median(sim)).astype(np.int32)
z=rng.integers(-1,2,size=(n,5)).astype(np.float32)/4
v=np.round(1e5*z.astype(float)@z.T).astype(np.int64)
for variant,similarity in enumerate([v,v,v+a*100000,v*a],1):
    ids,history,trace=greedy(csr_matrix(a),build(x,first),first,43,True,z,variant)
    chosen=list(first)
    for r,row in enumerate(trace):
        owner=ids[:len(chosen)][sim[:,chosen].argmax(1)]
        idx=np.arange(n)
        gain=np.where(sim.T>sim[idx,owner],similarity-similarity[owner,idx],0)
        if variant==2:np.fill_diagonal(gain,0)
        scores=gain.sum(1)
        scores[chosen]=np.iinfo(np.int64).min
        np.testing.assert_array_equal(row,scores)
        chosen.append(scores.argmax())
print('All spectral choices agree with dense scoring including the self-exclusion arm.')
