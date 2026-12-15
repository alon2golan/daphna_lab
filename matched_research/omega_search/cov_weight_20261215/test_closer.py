"""Independent check of the directed radius greedy and its pre-batch thresholds."""
import numpy as np
from scipy.sparse import csr_matrix
import closer


def test():
    rng=np.random.default_rng(901)
    for n in (33,67,120):
        for _ in range(24):
            src=rng.integers(10,size=(n,n))
            sim=src+src.T
            np.fill_diagonal(sim,30)
            edges=sim>=13
            g=csr_matrix(edges)
            labeled=rng.choice(n,9,replace=False)
            threshold=np.full(n,-np.inf)
            closer.update(g,sim[edges],threshold,labeled)
            true=np.where(edges[labeled],sim[labeled],-np.inf).max(0)
            np.testing.assert_array_equal(true,threshold)
            active=edges & (sim>true)
            weights=rng.integers(6,size=n)
            if _==0: weights[:]=0
            actual=closer.choose(g,sim[edges],threshold,labeled,weights,6)
            picks=[]
            unused=np.ones(n,dtype=bool)
            unused[labeled]=False
            for step in range(len(actual)):
                degree=active@(unused*weights)
                if degree.max()==0:
                    weights=np.ones_like(weights)
                    degree=active@(unused*weights)
                best=degree.argmax()
                picks.append(best)
                unused[active[best]]=False
            np.testing.assert_array_equal(picks,actual)
    print("Directed sparse selections exactly match a dense replay, including ties and exhausted votes.")


if __name__=='__main__':
    test()
