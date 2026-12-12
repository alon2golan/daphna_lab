"""Create per-target weights from the training split only."""
import json
from pathlib import Path
import hashlib
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
sys.path.insert(0,str(LIB/'classifier_grid_20261212'))
from core import validated, metadata, frozen, CACHE

METHODS=['neighbor_signal','neighbor_global','self_signal']


def energy(z,r):
    u=r.astype(np.float64)
    u-=u.mean(0)
    C=u.T@u/len(u)
    del u
    eig,V=np.linalg.eigh(C)
    floor=eig.mean()*1.e-6
    assert floor>0
    inv=(V/np.maximum(eig,floor))@V.T
    q=np.einsum('ij,ij->i',z@inv,z)
    assert np.isfinite(q).all() and q.min()>=0 and q.mean()>0
    return q/q.mean()


def run(bank):
    train,_,_,ids,*_=validated(bank)
    del _
    out=HERE/bank
    out.mkdir(exist_ok=True)
    ops=frozen()
    z=ops['unit'](train)
    near=np.load(CACHE/f'{bank}_exact13.npy')
    nh=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest()
    archive=json.loads((LIB/'prototype_maxherding_20261211'/bank/'audit.json').read_text())
    assert nh==archive['neighbor_hash']
    mean=z.mean(0,dtype=np.float64)
    local_means=np.empty_like(z)
    for lo in range(0,len(z),512):
        ix=slice(lo,lo+512)
        local_means[ix]=z[near[ix]].mean(axis=1)
    r=z-local_means
    np.testing.assert_allclose(ops['local_residuals'](z,near),r,atol=0,rtol=0)
    table=dict(neighbor_signal=energy(local_means-mean,r),
               neighbor_global=energy(local_means-mean,z),
               self_signal=energy(z-mean,r))
    f=out/'weights.npz'
    np.savez_compressed(f,**table)
    desc=metadata(bank)
    proof=dict(eligible_sha256=desc['eligible_sha256'],feature_sha256=archive['feature_sha256'] if 'feature_sha256' in archive else desc['feature_sha256'],
               n=len(ids),neighbor_hash=nh,weights_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
               quantiles={m:np.quantile(v,[0,.1,.5,.9,1]).tolist() for m,v in table.items()})
    (out/'features.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(bank,proof['quantiles']['neighbor_signal'],flush=True)


if __name__=='__main__':
    # Check the Mahalanobis expression on an exact covariance.
    v=np.array([[1.,2.],[3.,-1.],[0.,1.],[2.,.5]])
    x=np.array([[-2.,1.],[1.,3.],[1.,-2.],[0.,-2.]])
    d=np.diag(v@np.linalg.inv(np.cov(x.T,bias=True))@v.T)
    np.testing.assert_allclose(energy(v,x),d/d.mean(),atol=1e-12,rtol=0)
    for name in ['byol','simclr','imagenet50']:
        run(name)
