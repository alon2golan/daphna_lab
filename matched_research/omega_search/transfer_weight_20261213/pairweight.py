"""Test top-two evidence and overlap using a frozen acquisition posterior."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from ambiguity import product
from tasks import HERE,CASES
from stress import LIB,link
from adaptive_weight import route_byol

ARMS=tuple(f"{m}_{k}" for k in ("pc","max","release") for m in ("evidence","affinity"))
CONTROL="either_release"


def jobs():
    for condition in CASES:
        banks=("imagenet50","byol","simclr") if condition=="clean" else ("byol","simclr")
        for bank in banks:
            for kernel in (("release","max","pc") if bank=="imagenet50" else ("pc","max","release")):
                for weight in ("evidence","affinity"):
                    yield bank,condition,f"{weight}_{kernel}"
                if bank!="imagenet50" and kernel=="release":
                    yield bank,condition,CONTROL


def weights(p,kind):
    """2ab/(a+b) is the harmonic mean. A constant times a weight gives the same argmax."""
    assert kind in ("either","evidence","affinity")
    p=np.asarray(p,dtype=np.float64)
    assert p.ndim==2 and p.shape[1]>=2 and np.isfinite(p).all() and p.min()>=0.
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=1.e-9,rtol=0.)
    v=np.partition(p,-2,axis=1)
    floor=np.minimum(v[:,:-2].mean(axis=1),v[:,-2]) if p.shape[1]>2 else np.zeros(len(p))
    if p.shape[1]>2:
        floor=np.where(v.min(axis=1)==v[:,-2],v[:,-2],floor)
    a,b=v[:,-1]-floor,v[:,-2]-floor
    mass=a+b
    u=np.divide(2*b,mass,out=np.ones_like(a),where=mass>0)
    g=u*(2-u)
    if kind=="affinity":w=np.sqrt(g)
    elif kind=="evidence":w=mass*g
    else:
        # Preserve the Gini control's original numerical expression.
        u=product.binary.chance.uncertainty(p,"chance_margin")
        w=u*(2-u)
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1+1.e-10
    return w,dict(mean_excess=float(mass.mean()),tied=int(np.count_nonzero(mass==0)))


class Pair(product.Product):
    needs_teacher=False

    def __init__(self,arm):
        assert arm in ARMS
        self.arm=arm

    def setup_max(self,state,near):
        self.stats={"fallback":0}

    def score(self,p,margin,ids,arm):
        assert arm==self.arm
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1e-6)
        return weights(p,arm.split("_")[0])


def released(bank,case,arm,scope):
    """Use exactly the calibrated top-two substitution point of the earlier Gini study."""
    for f in ("cold.npz","certified.json"):
        link(LIB/"transfer_uncertainty_20261212/released"/bank/f,HERE/bank/f)
    prior=LIB/"classifier_leverage_20261212"
    orig=LIB/"coverage_margin_20261212"
    sys.path[:]=[str(prior),str(orig)]+[v for v in sys.path if Path(v or ".").resolve()!=HERE]
    pinned=product.binary.pinned
    release=pinned(orig/"release.py","4fa808fdef4264976c6a0daa0cfd1264dd069c5769912aadea7bf129ecf39fdb","pair_hook")
    lab=pinned(prior/"study.py","b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb","pair_release")
    if bank=="byol":route_byol(lab,case)
    def transformed(p,method):
        if method=="uherding":return product.binary.chance.uncertainty(p,method)
        assert method=="chance_margin"
        return weights(p,arm.split("_")[0])[0]
    def selector(base,method,trace):
        assert method in (arm,"paired_margin","identity_probe")
        trace["formula"]=arm
        return release.replace(base,"released_chance" if method==arm else method,trace)
    release.lab=lab
    release.chance=SimpleNamespace(uncertainty=transformed)
    lab.ROOT,lab.METHODS,lab.changed_selector=HERE,(arm,),selector
    if scope=="screen":lab.Experiment(bank,case).run(arm)
    lab.fit(bank,case,arm,scope)


def run(i,scope="screen"):
    bank,case,arm=list(jobs())[i]
    assert (HERE/"pairweight.txt").read_text().splitlines()[i].split()==[bank,case,arm]
    if arm.endswith("_release"):
        released(bank,case,arm,scope)
    else:
        assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
        import run_regret as core
        core.ROOT,core.ARMS=HERE,ARMS
        core.run(bank,case,arm,scope,external=Pair(arm))


def check():
    rng=np.random.default_rng(9037)
    for c in (2,5,50,100):
        p=rng.dirichlet(np.ones(c),size=500)
        a=np.sort(p,axis=1)[:,::-1]
        r=a[:,2:].mean(axis=1) if c>2 else np.zeros(len(a))
        x,y=a[:,0]-r,a[:,1]-r
        u=weights(p,"either")[0]
        w=weights(p,"evidence")[0]
        v=weights(p,"affinity")[0]
        np.testing.assert_allclose(w,4*x*y/(x+y),atol=1.e-12)
        np.testing.assert_allclose(v,2*np.sqrt(x*y)/(x+y),atol=1.e-12)
        np.testing.assert_allclose(v*v,u,atol=1.e-12)
        for k in ("affinity","evidence","either"):
            z=weights(p,k)[0]
            np.testing.assert_allclose(weights(p[:,::-1],k)[0],z,atol=1.e-12)
            if c>2:
                polluted=.61*p+.39/c
                np.testing.assert_allclose(weights(polluted,k)[0],(.61 if k=="evidence" else 1)*z,atol=1.e-12)
            else:
                np.testing.assert_allclose(weights(p,"evidence")[0],4*p[:,0]*p[:,1])
    ex=np.array([[.45,.45,.05,.05],[.27,.27,.23,.23],[.25]*4,[1.,0,0,0]])
    np.testing.assert_allclose(weights(ex,"evidence")[0],[.80,.08,0.,0.])
    np.testing.assert_allclose(weights(ex,"affinity")[0],[1.,1.,1.,0.])
    assert len(list(jobs()))==len(set(jobs()))==34


if __name__=="__main__":
    check()
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
