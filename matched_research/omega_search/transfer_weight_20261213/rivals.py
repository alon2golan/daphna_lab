"""Separate background correction from counting additional alternatives."""
import numpy as np
import sys
from multiclass import adjusted

KINDS=("rawrest","duel")


def jobs():
    for kernel in ("release","pc","max"):
        for kind in KINDS:
            yield "imagenet50","clean",kind+"_"+kernel
    for case in ("clean","cifar100n"):
        for kernel in ("pc","max","release"):
            for bank in ("simclr","byol"):
                yield bank,case,"rest_"+kernel


def weigh(p,kind):
    assert kind in KINDS
    v=p if kind=="rawrest" else adjusted(p)
    top=np.partition(v,-2,axis=1)
    a,b=top[:,-1],top[:,-2]
    w=2*a*(1-a if kind=="rawrest" else b)
    assert np.isfinite(w).all() and w.min()>=-1.e-10 and w.max()<=.5+1.e-9
    return np.clip(w,0,.5),dict(mean_leader=float(a.mean()),mean_runner=float(b.mean()),
                                  tail_weight=float((2*a*(1-a-b)).mean()))


def check():
    from multiclass import weigh as base
    rng=np.random.default_rng(734)
    for c in (3,50,100):
        p=rng.dirichlet(np.ones(c)*.2,150)
        v=adjusted(p)
        w=weigh(p,"duel")[0]
        original=weigh(p,"rawrest")[0]
        assert np.all(w<=base(p,"rest")[0]+1.e-14)
        for i in range(10):
            a,b=np.argsort(-v[i])[:2]
            np.testing.assert_allclose(w[i],sum(s*t for j,s in enumerate(v[i])
                for k,t in enumerate(v[i]) if {j,k}=={a,b}))
            a=p[i].argmax()
            np.testing.assert_allclose(original[i],sum(s*t for j,s in enumerate(p[i])
                for k,t in enumerate(p[i]) if (j==a)!=(k==a)))
        np.testing.assert_allclose(w,weigh(.8*p+.2/c,"duel")[0],atol=1.e-12)
        for arm in KINDS:
            np.testing.assert_allclose(weigh(p,arm)[0],weigh(p[:,::-1],arm)[0],atol=1.e-13)
    p=np.array([[.50,.25,.25,0.]])
    np.testing.assert_allclose([weigh(p,k)[0][0] for k in KINDS],[.5,.24])
    assert len(list(jobs()))==len(set(jobs()))==18
    for b,_,m in jobs():
        if b!="imagenet50":assert (b,"cifar100n",m) in set(jobs())


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for row in jobs():print(*row)
    else:
        from vote import run
        run(int(sys.argv[1]),group="rivals")
