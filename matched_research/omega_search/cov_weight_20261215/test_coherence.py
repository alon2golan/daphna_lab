from coherence import versions
from scipy.sparse import csr_matrix
import numpy as np
import fraction
from pilot import unit
rng=np.random.default_rng(213)
n=84
a=rng.random((n,n))<.05
a=a|a.T|np.eye(n,dtype=bool)
near=np.array([rng.choice(np.delete(np.arange(n),i),13,False) for i in range(n)])
z=unit(rng.normal(size=(n,22))).astype(np.float32)
h,_=fraction.support(csr_matrix(a),near)
p=h.toarray().T.astype(float)
p/=p.sum(1)[:,None]
s=np.maximum(0,z.astype(float)@z.astype(float).T)
f=a@p
w=np.take_along_axis(s,near,axis=1).mean(1)
for (m,k),target in zip(versions(csr_matrix(a),h,z),[f,(a*s)@p,f*s,f*w,f/p.sum(0)],strict=True):
    np.testing.assert_allclose(k.toarray()/1e5,target,atol=7e-6)
    seq=fraction.lazy(k,np.array([],int),17)
    memory=np.zeros(n)
    for i in seq:
        dense=k.toarray()
        assert np.maximum(0,dense-memory).sum(1).argmax()==i
        memory=np.maximum(memory,dense[i])
print('All five sparse credits and the empty start match dense evaluation.')
