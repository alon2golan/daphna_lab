"""Compute a conditional disagreement and its reducible component."""
import numpy as np

ARMS=('regret_pc','regret_max','total_pc','total_max')


def score(p,votes,arm):
    p=np.asarray(p,dtype=np.float64)
    assert p.ndim==2 and len(votes)==len(p) and votes.ndim==2
    assert np.isfinite(p).all() and p.min()>=0
    assert votes.min()>=0 and votes.max()<p.shape[1]
    np.testing.assert_allclose(p.sum(axis=1),1.,rtol=0,atol=1e-9)
    # The mode count avoids constructing a second dense posterior.
    counts=(votes[:,:,None]==votes[:,None,:]).sum(axis=2).max(axis=1)
    mode=counts/votes.shape[1]
    match=np.take_along_axis(p,votes,axis=1).mean(axis=1)
    assert arm in ARMS and (match<=mode+1e-10).all()
    w=(mode if arm.startswith('regret') else 1)-match
    return np.clip(w,0,1),mode


def check():
    p=np.array([[.95,.05],[.95,.05],[.5,.5],[.1,.9]])
    votes=np.array([[0]+[1]*9,[0,1]*5,[1]*10,[0]*10])
    for arm in ARMS:
        val,mode=score(p,votes,arm)
        np.testing.assert_allclose(mode,[.9,.5,1,1])
        expected=[.76,0,.5,.9] if arm.startswith('regret') else [.86,.5,.5,.9]
        np.testing.assert_allclose(val,expected)
        np.testing.assert_allclose(val,score(p[:,::-1],1-votes,arm)[0])
    rng=np.random.default_rng(106)
    for c in (4,50,100):
        p=rng.dirichlet(np.ones(c),size=535)
        labels=rng.integers(0,c,(len(p),13))
        q=np.array([np.bincount(row,minlength=c) for row in labels])/13
        w=score(p,labels,'regret_max')[0]
        expected=((q.max(1,keepdims=True)-q)*p).sum(1)
        np.testing.assert_allclose(w,expected,atol=2e-14)
        q2=.6*q+.4/c
        np.testing.assert_allclose(.6*w,q2.max(1)-(q2*p).sum(1),atol=2e-14)
    return True


if __name__=='__main__':
    print('Exact costs, label permutation, affine contamination and dense reference checked',check())
