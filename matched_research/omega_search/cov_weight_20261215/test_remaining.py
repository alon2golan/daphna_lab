from remaining import greedy,METHODS
from fraction import support
from spread import kernels
from scipy.sparse import csr_matrix
import numpy as np
rng=np.random.default_rng(83)
for n in [170,255]:
    a=rng.random((n,n))<.006
    a=a|a.T|np.eye(n,dtype=bool)
    g=csr_matrix(a)
    near=np.array([rng.choice(np.delete(np.arange(n),i),13,False) for i in range(n)])
    h,_=support(g,near)
    p=h.toarray().T.astype(float)
    p/=p.sum(1,keepdims=True)
    _,f=next(kernels(g,h))
    for name in METHODS:
        k=g.astype(np.int32) if name=='binary' else f
        d=k.toarray()
        chosen=[0,2]
        true=[]
        for b in range(2,30):
            open_mask=~a[chosen].any(0)
            w=open_mask if name=='stop' else (open_mask@p)/p.sum(0)
            scores=np.maximum(d-d[chosen].max(0),0)@np.rint(w*100000).astype(np.int64)
            scores[chosen]=-1
            chosen.append(scores.argmax())
            true.append(scores.max())
        log=[]
        np.testing.assert_array_equal(greedy(k,g,h,np.array([0,2]),name,30,log),chosen)
        np.testing.assert_array_equal(log,true)
print('Dynamic weights, scores and chosen images match dense greedy after each update.')
