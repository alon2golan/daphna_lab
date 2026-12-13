"""Give the target a direct vote alongside the expected contribution from neighboring images."""
import hashlib
import sys
import numpy as np

from ambiguity import product
from tasks import HERE,CASES

ARMS=tuple(k+"_"+p for k in ("own","direct") for p in ("max","pc"))


def jobs():
    for case in CASES:
        for bank in ("imagenet50","simclr","byol"):
            if bank=="imagenet50" and case=="cifar100n":
                continue
            for parent in (("max","pc") if bank=="imagenet50" else ("pc","max")):
                for name in ("direct","own"):
                    yield bank,case,name+"_"+parent


def score(k,s,r,u,kind):
    assert kind in ("direct","own")
    return (k*s*r+(u if kind=="direct" else r))/(k+1)


class OwnVote(product.Product):
    def __init__(self,arm):
        assert arm in ARMS
        self.arm=arm
        self.needs_teacher=True

    def score(self,p,margin,ids,arm,votes=None):
        assert arm==self.arm and votes is not None
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1e-6)
        k=self.near.shape[1]
        if arm.endswith("_pc"):
            covered=np.zeros(len(p))
            covered[self.graph[ids].indices]=1
            s=product.binary.shared.score(self.graph,covered,ids,self.near)
        else:
            s=product.gaussian.share(self.graph,self.state.coverage,ids,self.near)
        r,_=product.regret.score(p,votes,"regret_max")
        u=product.binary.chance.uncertainty(p,"chance_margin")
        w=score(k,s,r,u,arm.split("_")[0])
        assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1+1e-8
        return w,dict(mean_shared=float(s.mean()),mean_r=float(r.mean()),mean_uncertainty=float(u.mean()),
                      prior_fallbacks=self.stats["fallback"])


def check():
    from scipy.sparse import csr_matrix
    from types import SimpleNamespace
    rng=np.random.default_rng(317)
    n=50
    a=rng.random((n,n))<.08
    g=a|a.T|np.eye(n,dtype=bool)
    ids=np.array([0,1,2])
    nn=np.array([rng.choice(np.delete(np.arange(n),j),13,replace=False) for j in range(n)])
    counts=rng.integers(0,6,(n,13))
    q=np.eye(6)[counts].mean(axis=1)
    p=rng.dirichlet(np.ones(6),n)
    gap=product.binary.chance.uncertainty(p,"uherding")
    u=product.binary.chance.uncertainty(p,"chance_margin")
    graph=csr_matrix(g.astype(float))
    coverage=g[ids].any(axis=0)
    state=SimpleNamespace(values=graph.data,columns=graph.indices,indptr=graph.indptr,coverage=coverage.astype(float))
    active=g & ~coverage[None,:]
    for arm in ARMS:
        rule=OwnVote(arm)
        rule.setup_max(state,nn)
        w,_=rule.score(p,gap,ids,arm,counts)
        for j in np.flatnonzero(~coverage):
            r=q[j].max() - p[j]@q[j]
            direct=u[j] if arm.startswith("direct") else r
            # Enumerate the useful centers of j, counting all 13 possible neighbors, plus j.
            target=np.mean([direct+r*active[i,nn[j]].sum() for i in np.flatnonzero(active[:,j])])/14.
            np.testing.assert_allclose(w[j],target,atol=1.e-12)
    np.testing.assert_allclose(score(13,0.,.8,.3,"own"),.8/14)
    np.testing.assert_allclose(score(13,0.,.8,.3,"direct"),.3/14)


def run(i,phase="screen"):
    check()
    bank,case,arm=list(jobs())[i]
    assert (HERE/"selfvote.txt").read_text().splitlines()[i].split()==[bank,case,arm]
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    import run_regret as core
    core.ROOT,core.ARMS=HERE,ARMS
    core.run(bank,case,arm,phase,external=OwnVote(arm))


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for item in jobs():print(*item)
    else:
        run(int(sys.argv[1]))
