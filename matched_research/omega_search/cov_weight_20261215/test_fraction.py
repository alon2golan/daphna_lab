import numpy as np
from scipy.sparse import csr_matrix
from fraction import lazy,support


def test():
    gen=np.random.default_rng(20)
    for n in (31,55,87):
        y=gen.random((n,n))<.07
        g=y|y.T|np.eye(n,dtype=bool)
        near=np.vstack([gen.choice(np.delete(np.arange(n),i),13,replace=False) for i in range(n)])
        h,q=support(csr_matrix(g),near)
        np.testing.assert_array_equal(q.toarray(),g.astype(int)@h.toarray().T)
        for kernel in [q,q.multiply(csr_matrix(g)),q+14*csr_matrix(g),csr_matrix(g)@h]:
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
