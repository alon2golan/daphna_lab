"""A local squared forecast gap with a distinct-neighbor correction."""
from itertools import product
import sys
import numpy as np

KINDS=("brier","distinct")


def jobs():
    for kernel in ("max","pc","release"):
        for kind in KINDS:
            yield "imagenet50","clean",kind+"_"+kernel
    for case in ("clean","cifar100n"):
        for bank in ("byol","simclr"):
            for kernel in ("pc","max"):
                for kind in KINDS:
                    yield bank,case,kind+"_"+kernel


def terms(p,votes):
    assert p.ndim==votes.ndim==2 and len(votes)==len(p) and votes.shape[1]>1
    assert np.isfinite(p).all() and p.min()>=0 and votes.min()>=0 and votes.max()<p.shape[1]
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-9,rtol=0.)
    k=votes.shape[1]
    # Compute mean e(c_i) without constructing a neighbor-by-class tensor.
    q=np.zeros_like(p,dtype=np.float64)
    np.add.at(q,(np.arange(len(q))[:,None],votes),1)
    q/=k
    gap=.5*((p-q)**2).sum(1)
    correction=(1-(q*q).sum(1))/(2*(k-1))
    return gap,correction


def weigh(p,votes,kind):
    assert kind in KINDS and votes.shape[1]==13
    gap,bias=terms(p,votes)
    w=gap if kind=="brier" else (gap-bias).clip(min=0)
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1.+1.e-12
    return w,dict(mean_square_gap=float(gap.mean()),mean_correction=float(bias.mean()),
                  clipped_fraction=float((gap<bias).mean()),zero_fraction=float((w==0).mean()))


def check():
    # Brier regret and cross products of distinct residuals, evaluated directly.
    rng=np.random.default_rng(814)
    for c in (3,50,100):
        p=rng.dirichlet(np.ones(c),15)
        votes=rng.integers(0,c,(len(p),13))
        gap,bias=terms(p,votes)
        for i,s in enumerate(votes):
            z=np.eye(c)[s]
            q=z.mean(axis=0)
            expected=.5*np.mean(((z-p[i])**2).sum(1)-((z-q)**2).sum(1))
            pairs=[(x-p[i])@(y-p[i]) for j,x in enumerate(z) for k,y in enumerate(z) if j!=k]
            np.testing.assert_allclose(gap[i],expected,atol=1.e-14)
            np.testing.assert_allclose(gap[i]-bias[i],np.mean(pairs)/2,atol=1.e-14)
        for kind in KINDS:
            w=weigh(p,votes,kind)[0]
            np.testing.assert_allclose(w,weigh(p[:,::-1],c-1-votes[:,::-1],kind)[0],atol=1.e-13)
    # Enumerate all possible votes for a fixed iid teacher, before clipping.
    truth=np.array([.5,.35,.15])
    for k in (2,3,5):
        v=np.array(list(product(range(3),repeat=k)))
        p=np.repeat([[.1,.62,.28]],len(v),axis=0)
        gap,bias=terms(p,v)
        expected=.5*np.sum((p[0]-truth)**2)
        np.testing.assert_allclose(truth[v].prod(1)@(gap-bias),expected,atol=1.e-14)
    p=np.array([[10/13,3/13],[.3,.7],[.2,.8]])
    votes=np.array([[0]*10+[1]*3,[0]*10+[1]*3,[1]*13])
    a,b=terms(p,votes)
    assert a[0]==0 and b[0]>0 and b[2]==0
    np.testing.assert_allclose(weigh(p,votes,"distinct")[0],[0.,(10/13-.3)**2-30/(13**2*12),.04])
    assert len(list(jobs()))==len(set(jobs()))==22
    for bank,c,m in jobs():
        if bank!="imagenet50":assert (bank,"cifar100n",m) in set(jobs())


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for row in jobs():print(*row)
    else:
        from vote import run
        run(int(sys.argv[1]),group="quadratic")
