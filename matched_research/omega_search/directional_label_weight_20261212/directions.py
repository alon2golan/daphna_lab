import numpy as np
from scipy import sparse


def alignment(kernel, indices, labels, owners, classes, shuffle=False):
    """Compute centered projections in blocks using log K = const + 2 z_i^T z_j."""
    labels=np.asarray(labels,dtype=np.int64)
    indices=np.asarray(indices,dtype=np.int64)
    assert len(indices)==len(labels) and (owners>=0).all()
    if shuffle:
        rng=np.random.default_rng(np.random.SeedSequence([20261212,len(indices)]))
        labels=labels[rng.permutation(len(labels))]
    k=len(labels)
    membership=sparse.csr_matrix((np.ones(k),(labels,np.arange(k))),shape=(classes,k))
    anchor_keys,local_owner=np.unique(owners,return_inverse=True)
    center=np.log(kernel[np.ix_(indices,anchor_keys)].astype(np.float64))
    out=np.ones(len(kernel),dtype=np.float64)
    for start in range(0,len(kernel),1024):
        part=slice(start,min(start+1024,len(kernel)))
        residual=np.log(kernel[indices,part].astype(np.float64))-center[:,local_owner[part]]
        residual-=residual.mean(0)
        squared=(1-1/classes)*np.einsum('ij,ij->j',residual,residual)
        sums=membership@residual
        np.divide(np.einsum('ij,ij->j',sums,sums),squared,out=out[part],where=squared>1e-20)
    if not np.any(out>0):out.fill(1)
    assert np.isfinite(out).all() and np.min(out)>=0
    return out


def verify():
    from itertools import product,permutations
    z=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.],[.6,.8],[-.8,.6],[.8,-.6]])
    selection=np.arange(4);cls=3;y=np.array([0,1,1,2])
    kernel=np.exp(-((z[:,None]-z[None,:])**2).sum(2)); nearest=selection[kernel[selection].argmax(0)]
    omega=alignment(kernel,selection,y,nearest,cls)
    centered=z[selection]-z[selection].mean(0)
    for j in range(len(z)):
        r=centered@(z[j]-z[nearest[j]])
        w=sum(r[y==c].sum()**2 for c in range(cls))/((1-1/cls)*(r@r)) if r@r else 1.
        np.testing.assert_allclose(omega[j],w,rtol=1e-10,atol=1e-12)
    e=.3;mean=np.zeros(len(z));fixed=np.zeros(len(z));mass=0.
    for event in product(range(cls),repeat=len(y)):
        v=np.array(event);changed=np.count_nonzero(v!=y)
        score=alignment(kernel,selection,v,nearest,cls);mean+=score*(1-e)**(len(y)-changed)*(e/(cls-1))**changed
        if changed==2:
            probability=1/(6*(cls-1)**2);fixed+=score*probability;mass+=probability
    gamma=1-cls*e/(cls-1)
    test=np.array([4,5,6]);np.testing.assert_allclose(mean[test],(1+gamma**2*(omega-1))[test],atol=1e-12)
    fraction=.5;gamma2=(1-cls*fraction/(cls-1))**2-(cls/(cls-1))**2*fraction*(1-fraction)/(len(y)-1)
    np.testing.assert_allclose(mass,1);np.testing.assert_allclose(fixed[test],(1+gamma2*(omega-1))[test],atol=1e-12)
    shuffled=np.mean([alignment(kernel,selection,np.array(v),nearest,cls) for v in permutations(y)],axis=0)
    n=np.bincount(y);expected=(len(y)**2-n@n)/(len(y)*(len(y)-1)*(1-1/cls))
    np.testing.assert_allclose(shuffled[test],expected,atol=1e-12)


if __name__=='__main__':verify()
