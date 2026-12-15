from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import eigsh
import pilot
from nearest import CACHE

def graph_basis(near,classes):
    n,k=near.shape
    a=csr_matrix((np.ones(n*k),near.ravel(),np.arange(n+1)*k),shape=(n,n))
    a=a+a.T
    d=diags(1/np.sqrt(np.asarray(a.sum(axis=1)).ravel()))
    a=(d@a@d).tocsr()
    start=np.random.default_rng(0).normal(size=n)
    vals,vec=eigsh(a,which='LA',k=classes+1,tol=1e-7,v0=start)
    idx=np.argsort(-vals)[:classes]
    u=np.ascontiguousarray(vec[:,idx])
    residual=np.linalg.norm(a@u-u*vals[idx],axis=0).max()
    np.testing.assert_allclose(u.T@u,np.eye(classes),atol=1e-7)
    assert residual<1e-5
    return pilot.unit(u).astype(np.float32), vals, residual

if __name__=='__main__':
    for b in sys.argv[1:]:
        x,near,*_=pilot.validated(b)
        z,vals,r=graph_basis(near,50 if b=='imagenet50' else 100)
        print(b,z.shape,vals[:2],vals[-1],r,flush=True)
        np.savez(CACHE/f'basis_{b}.npz',z=z,vals=vals,residual=r,feature=pilot.metadata(b)['feature_sha256'])
