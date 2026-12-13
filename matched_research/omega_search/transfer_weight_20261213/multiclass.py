"""A single substitution in the uncertainty vector, including multiway decisions."""
import sys
import numpy as np

KINDS=("allgini","rest","standard")
ABSENT=np.finfo(float).eps


def adjusted(p):
    """Clip excess above average residual probability, then normalize."""
    assert p.ndim==2 and p.shape[1]>2 and np.isfinite(p).all() and p.min()>=0.
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1.e-9,rtol=0.)
    r=np.partition(p,-2,axis=1)[:,:-2].mean(axis=1,keepdims=True)
    x=np.maximum(p-r,0.)
    m=x.sum(axis=1,keepdims=True)
    # Exact ties can otherwise produce a tiny positive residual in every class.
    return np.divide(x,m,out=np.full_like(x,1./p.shape[1]),where=m>ABSENT)


def weigh(p,kind):
    v=p if kind=="standard" else adjusted(p)
    if kind=="rest":
        top=v.max(axis=1)
        val=2*top*(1-top)
    else:
        assert kind in ("standard","allgini")
        val=1-(v*v).sum(axis=1)
    assert np.isfinite(val).all() and val.min()>=-1.e-10 and val.max()<=1.
    return np.clip(val,0.,1.),dict(active_classes=float((v>0).sum(axis=1).mean()),
                                  avg_max=float(v.max(axis=1).mean()))


def jobs():
    for kernel in ("release","max","pc"):
        for kind in KINDS:
            yield "imagenet50","clean",kind+"_"+kernel


def check():
    gen=np.random.default_rng(267)
    p=gen.dirichlet(np.ones(50)*.3,size=300)
    q=adjusted(p)
    np.testing.assert_allclose(q.sum(axis=1),1)
    for a in (.1,.5,.9):
        np.testing.assert_allclose(adjusted((1-a)*p+a/50),q,atol=2.e-14)
    for kind in KINDS:
        np.testing.assert_allclose(weigh(p,kind)[0],weigh(p[:,::-1],kind)[0],atol=1.e-15)
    assert np.all(weigh(p,"allgini")[0]+1.e-12>=weigh(p,"rest")[0])
    # Exhaustively count disagreement between the two categorical draws.
    for row in q[:12]:
        top=row.argmax()
        both=sum(x*y for i,x in enumerate(row) for j,y in enumerate(row) if i!=j)
        changed=sum(x*y for i,x in enumerate(row) for j,y in enumerate(row) if (i==top)!=(j==top))
        assert abs(1-row@row-both)<1.e-12 and abs(2*row[top]*(1-row[top])-changed)<1.e-12
    small=np.array([[.6,.3,.05,.05],[.25]*4,[1.,0.,0.,0.],[.5,.25,.25,0.]])
    np.testing.assert_allclose(adjusted(small)[0],[.6875,.3125,0,0])
    np.testing.assert_allclose(weigh(small,"allgini")[0],[.4296875,.75,0,.56])
    np.testing.assert_allclose(weigh(small,"rest")[0],[.4296875,.375,0,.48])
    assert len(set(jobs()))==len(list(jobs()))==9


if __name__=="__main__":
    check()
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:
        from vote import run
        run(int(sys.argv[1]),group="multiclass")
