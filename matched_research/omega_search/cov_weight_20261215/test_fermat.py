"""Small exact comparisons with independent all-pairs paths and dense greedy."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import floyd_warshall
from fermat import paths, lengths, pick, POWERS

def test():
    rng=np.random.default_rng(1216)
    for radius in (.42,.67):
        x=rng.normal(size=(103,5))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        d=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
        g=csr_matrix(d<radius)
        scaled=lengths(x,g,radius)
        for p in POWERS:
            graph=paths(g,scaled**p)
            dense=floyd_warshall(csr_matrix(d**p))<=radius**p
            np.testing.assert_array_equal(dense,graph.toarray())
            for include in (True,False):
                a=dense.copy()
                if not include:np.fill_diagonal(a,False)
                ids=pick(graph,include)
                chosen=np.zeros(len(x),bool)
                for i in ids:
                    score=a.sum(1)
                    score[chosen]=-1
                    assert score[i]>0 and score.argmax()==i
                    a[:,a[i].copy()]=False
                    chosen[i]=True
                assert not a[~chosen].any()
    print('Matched all-pairs shortest paths, coverage with and without self, and all greedy choices.')
if __name__=='__main__':test()
