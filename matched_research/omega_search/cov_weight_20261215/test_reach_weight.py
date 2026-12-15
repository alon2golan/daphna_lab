"""Verify dynamic weights against independently recomputed full scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.sparse import csr_matrix
from reach_weight import Discount,pc,max_weight
from selector import prepare

def test():
    rng=np.random.default_rng(1648)
    n=157
    g=rng.random((n,n))<.004
    g=g|g.T|np.eye(n,dtype=bool)
    h=rng.random((n,n))<.02
    h=h|h.T|g
    k=rng.normal(size=(n,24))
    k/=np.linalg.norm(k,axis=1,keepdims=True)
    k=np.exp(2*k@k.T-2).astype(np.float32)
    first=np.array([6,9,12])
    for kind in ('count','once'):
        for gaussian in (False,True):
            base=k.astype(float) if gaussian else g.astype(float)
            chosen=list(first)
            for _ in range(19):
                count=h[chosen].sum(0)
                omega=1/(1.+(count if kind=='count' else count>0))
                score=np.maximum(0,base-base[chosen].max(0))@omega
                score[chosen]=-1
                chosen.append(score.argmax())
            w=Discount(csr_matrix(h),first,kind)
            if gaussian:
                with TemporaryDirectory() as temp:
                    prepare(k,first,Path(temp))
                    ids,_=max_weight.Continuation(Path(temp)).query(w.omega,batch=19,decreasing_weights_after_pick=w.update)
                    actual=np.r_[first,ids]
            else:
                actual=pc(csr_matrix(g),w,first,22)
            np.testing.assert_array_equal(actual,chosen)
    print('Verified both discount weights and paired greedy rules against dense selection.')

if __name__=='__main__':test()
