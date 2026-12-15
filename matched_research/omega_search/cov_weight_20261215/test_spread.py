from spread import kernels
from fraction import lazy,support
import numpy as np
from scipy.sparse import csr_matrix
rng=np.random.default_rng(12)
for n in (44,61):
    a=rng.random((n,n))<.15
    a=a|a.T|np.eye(n,dtype=bool)
    near=np.array([rng.choice(np.delete(np.arange(n),i),13,False) for i in range(n)])
    h,_=support(csr_matrix(a),near)
    f=h.toarray().T.astype(float)
    f/=f.sum(1)[:,None]
    w=f.sum(0)
    k=a@f
    np.testing.assert_allclose(k.sum(1),a.sum(1))
    for (_,s),m in zip(kernels(csr_matrix(a),h),[k,k+a,k/np.sqrt(w),k/w,k.clip(max=1)],strict=True):
        actual=s.toarray()
        np.testing.assert_allclose(actual/100000,m,atol=6e-6)
        picked=[2,4]
        for i in range(15):
            g=(actual-actual[picked].max(0)).clip(min=0).sum(1)
            g[picked]=-1
            picked.append(g.argmax())
        np.testing.assert_array_equal(lazy(s,np.array([2,4]),17),picked)
print("Conserved target credit and matched dense selectors for all five spread rules.")
