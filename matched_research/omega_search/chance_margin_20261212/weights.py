"""Conditional two-class uncertainty, with or without a background subtraction."""
import numpy as np

ARMS=('chance_margin','pair_margin')


def project(probabilities,method):
    p=np.asarray(probabilities,dtype=np.float64)
    assert p.ndim==2 and p.shape[1]>=2 and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-10,rtol=0)
    if method=='uherding':
        return probabilities,dict(fallback=False)
    if method not in ARMS:
        raise ValueError(method)
    ordered=np.partition(p,-2,axis=1)
    best=ordered[:,-1]
    second=ordered[:,-2]
    if method=='pair_margin' or p.shape[1]==2:
        floor=np.zeros_like(best)
    else:
        floor=np.minimum(ordered[:,:-2].mean(axis=1),second)
    a,b=best-floor,second-floor
    # The unmodified margin routine operates only on these two scores.
    top=np.divide(a,a+b,out=np.full_like(a,.5),where=a+b>0)
    q=np.column_stack((top,1-top))
    fallback=bool((top==1).all())
    if fallback:
        q.fill(.5)
    assert np.isfinite(q).all() and (q[:,0]>=q[:,1]).all()
    return q,dict(fallback=fallback,floor_mean=float(floor.mean()),two_class_ties=int((top==.5).sum()),
                  single_class=int((top==1).sum()))


def uncertainty(p,arm):
    q,_=project(p,arm)
    top=np.partition(q,-2,axis=1)
    return 1.-(top[:,-1]-top[:,-2])


def check():
    p=np.array([[.6,.3,.05,.05],[.25,.25,.25,.25],[.25,.25,.45,.05],[1.,0.,0.,0.]])
    np.testing.assert_allclose(uncertainty(p,'chance_margin'),[.625,1,.5,0],atol=1.e-14)
    np.testing.assert_allclose(uncertainty(p,'pair_margin')[0],2/3)
    rng=np.random.default_rng(347)
    for c in (3,10,50,100):
        x=rng.dirichlet(np.ones(c),size=640)
        w=uncertainty(x,'chance_margin')
        for eta in [.2,.3,.4,.5]:
            q=(1-eta*c/(c-1))*x+eta/(c-1)
            np.testing.assert_allclose(uncertainty(q,'chance_margin'),w,atol=3.e-12,rtol=0)
            np.testing.assert_allclose(uncertainty(q[:,::-1],'chance_margin'),w,atol=3.e-12,rtol=0)
        assert (w>=0).all() and (w<=1).all()
    for arm in ARMS:
        x=rng.dirichlet(np.ones(2),size=100)
        np.testing.assert_allclose(uncertainty(x,arm),uncertainty(x,'uherding'),atol=1.e-14)
        assert project(np.eye(4),arm)[1]['fallback']
    return True


if __name__=='__main__':
    print('Passed probability, noise symmetry, label permutation, binary and boundary tests',check())
