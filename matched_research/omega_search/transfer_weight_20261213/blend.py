"""Shared regret when both targets benefit, classifier disagreement otherwise."""
import hashlib
import sys
import numpy as np

from tasks import HERE,CASES
from ambiguity import product
from stress import link,LIB
from adaptive_weight import evaluate

ARMS=("blend_release","blend_max","blend_pc")


def jobs():
    for case in CASES:
        for bank in ("imagenet50","byol","simclr"):
            if bank=="imagenet50" and case=="cifar100n":continue
            for arm in ARMS if bank=="imagenet50" else reversed(ARMS):
                yield bank,case,arm


def blend(p,s,r):
    u=product.binary.chance.uncertainty(p,"chance_margin")
    d=u*(2-u)/2
    w=s*r+(1-s)*d
    assert np.isfinite(w).all() and w.min()>=-1.e-10 and w.max()<=1+1.e-10
    return np.clip(w,0,1)


class Blend(product.Product):
    needs_teacher=True

    def __init__(self,arm):
        assert arm in ARMS
        self.arm=arm

    def score(self,p,margin,ids,arm,votes=None):
        assert arm==self.arm and votes is not None
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1.e-6)
        if arm.endswith("_pc"):
            covered=np.zeros(len(p))
            covered[self.graph[ids].indices]=1
            s=product.binary.shared.score(self.graph,covered,ids,self.near)
        else:
            s=product.gaussian.share(self.graph,self.state.coverage,ids,self.near)
        r,_=product.regret.score(p,votes,"regret_max")
        w=blend(p,s,r)
        return w,dict(mean_shared=float(s.mean()),mean_regret=float(r.mean()),
                      mean_fallback_vote=float((w-s*r).mean()),prior_fallbacks=self.stats["fallback"])


def check():
    rng=np.random.default_rng(1405)
    p=rng.dirichlet(np.ones(10),50)
    r=rng.random(50)
    q,_=product.binary.chance.project(p,"chance_margin")
    d=2*q[:,0]*q[:,1]
    np.testing.assert_allclose(blend(p,np.zeros(50),r),d)
    np.testing.assert_allclose(blend(p,np.ones(50),r),r)
    common=rng.integers(0,2,(50,13))
    expected=np.where(common,r[:,None],d[:,None]).mean(axis=1)
    np.testing.assert_allclose(blend(p,common.mean(axis=1),r),expected)
    assert len(set(jobs()))==15


def run(i,scope="screen"):
    check()
    bank,case,arm=list(jobs())[i]
    assert (HERE/"blend.txt").read_text().splitlines()[i].split()==[bank,case,arm]
    if arm=="blend_release":
        for f in ("cold.npz","certified.json"):
            link(LIB/"transfer_uncertainty_20261212/released"/bank/f,HERE/bank/f)
        evaluate(bank,case,arm,scope,combine=blend)
    else:
        assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
        import run_regret as core
        core.ROOT,core.ARMS=HERE,ARMS
        core.run(bank,case,arm,scope,external=Blend(arm))


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for item in jobs():print(*item)
    else:run(int(sys.argv[1]))
