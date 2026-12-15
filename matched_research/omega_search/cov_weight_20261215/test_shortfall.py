from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.sparse import csr_matrix
from shortfall import Weights,pc
from max_weight import Continuation
from selector import prepare
from fraction import support
from spread import kernels

def check():
    rng=np.random.default_rng(17)
    n=193
    a=rng.random((n,n))<.011
    g=csr_matrix(a|a.T|np.eye(n,dtype=bool))
    near=np.array([rng.choice(np.delete(np.arange(n),i),13,False) for i in range(n)])
    h,_=support(g,near)
    _,f=next(kernels(g,h))
    t=f.toarray()
    k=rng.normal(size=(n,32))
    k/=np.linalg.norm(k,axis=1)[:,None]
    k=np.exp(2*k@k.T-2).astype(np.float32)
    first=np.array([9,4])
    for denom in (t.max(0),np.full(n,t.max())):
        for gaussian in (False,True):
            base=k.astype(float) if gaussian else g.toarray().astype(float)
            expected=list(first)
            for _ in range(25):
                omega=1-t[expected].max(0)/denom
                scores=np.maximum(0,base-base[expected].max(0))@omega
                scores[expected]=-1
                expected.append(scores.argmax())
            w=Weights(f,denom,first)
            if gaussian:
                with TemporaryDirectory() as temp:
                    prepare(k,first,Path(temp))
                    ids,_=Continuation(Path(temp)).query(w.omega,batch=25,decreasing_weights_after_pick=w.update)
                    actual=np.r_[first,ids]
            else:
                actual=pc(g,w,first,27)
            np.testing.assert_array_equal(actual,expected)
    print("Recomputed every gain from scratch for both native kernels and both shortfall weights.")
if __name__=='__main__':check()
