"""A dense replay to catch stale votes, future labels and pending-center leakage."""
import numpy as np
from scipy.sparse import csr_matrix
from supported_votes import select,METHODS,factor,winner
from immediate import immediate


def replay(rule,k,z,make,batch,n):
    s=np.zeros(len(z))
    a=np.zeros(len(z),int)
    ids=[]
    weight=np.ones(len(z))
    for i in range(n):
        if i and i%batch==0:
            u=make(np.array(ids))
            weight=u if rule=='live_product' else (1+s*u)/(1+s)
        w=np.rint(100000*weight/(1+s)).astype(int)
        gain=np.maximum(0,k-a)@w
        gain[ids]=-1
        j=np.argmax(gain)
        ids.append(j)
        a=np.maximum(a,k[j])
        s+=(z@z[j])**2
    return ids


def verify():
    assert winner()=='live_product'
    np.testing.assert_allclose(factor('supported',np.array([.1,.4,.3]),np.array([0,1,6])),[1,.7,.4])
    for seed in range(22):
        rng=np.random.default_rng(seed)
        z=rng.normal(size=(33,8))
        z/=np.linalg.norm(z,axis=1)[:,None]
        k=rng.integers(0,6,size=(33,33))
        k[k<4]=0
        np.fill_diagonal(k,6)
        sparse=csr_matrix(k)
        y=rng.integers(0,8,len(k))
        for m in METHODS:
            got=[]
            def mult(ids):
                return ((np.arange(len(k))+y[ids].sum())%6)/5
            def ask(g,ids,name):
                np.testing.assert_array_equal(g,z)
                assert name=='feature' and len(ids)==len(got)+5
                np.testing.assert_array_equal(ids[:len(got)],got)
                got.extend(ids[-5:])
                return mult(ids)
            actual=select(sparse,z,m,ask,23,5)
            np.testing.assert_array_equal(actual,replay(m,k,z,mult,5,23))
            np.testing.assert_array_equal(got,actual[:20])
            plain=immediate(sparse,z,23)
            np.testing.assert_array_equal(actual[:5],plain[:5])
            np.testing.assert_array_equal(select(sparse,z,m,lambda *_:np.ones(len(k)),23,5),plain)
    print('Dense timing controls, observed-prefix checks and 44 sparse replays passed')


if __name__=='__main__':
    verify()
