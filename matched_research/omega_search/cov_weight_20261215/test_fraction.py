import numpy as np
from scipy.sparse import csr_matrix
from fraction import lazy,support,STABLE,stable_kernel


def test():
    gen=np.random.default_rng(20)
    for n in (31,55,87):
        y=gen.random((n,n))<.07
        g=y|y.T|np.eye(n,dtype=bool)
        near=np.vstack([gen.choice(np.delete(np.arange(n),i),13,replace=False) for i in range(n)])
        h,q=support(csr_matrix(g),near)
        np.testing.assert_array_equal(q.toarray(),g.astype(int)@h.toarray().T)
        dense_m = h.toarray() @ g.astype(int)
        kernels = [stable_kernel(name,csr_matrix(g),q,14) for name in STABLE]
        expected = [dense_m,dense_m*g,dense_m+dense_m.T,dense_m*dense_m.T,
                    g*np.diag(dense_m),g*(15-np.diag(dense_m))]
        for computed,target in zip(kernels,expected,strict=True):
            np.testing.assert_array_equal(computed.toarray(),target)
        for kernel in [*kernels,q,q.multiply(csr_matrix(g)),q+14*csr_matrix(g),csr_matrix(g)@h]:
            k=kernel.tocsr()
            dense=k.toarray()
            picked=[2,7]
            for _ in range(16):
                gains=np.maximum(0,dense-dense[picked].max(0)).sum(1)
                gains[picked]=-1
                picked.append(int(gains.argmax()))
            np.testing.assert_array_equal(lazy(k,np.array([2,7]),18),picked)
    print("Sparse neighborhood counts and lazy gains match full enumeration.")


if __name__=='__main__':test()
