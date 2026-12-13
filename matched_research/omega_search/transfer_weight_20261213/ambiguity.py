"""Shared or ordinary two-draw ambiguity on the original acquisition kernels."""
import contextlib
import hashlib
import sys

import numpy as np

from tasks import HERE, BANKS, CASES
from extend import run as extend

LIB = HERE.parent
sys.path.insert(0, str(LIB/"co_coverage_20261212"))
import product
sys.path.pop(0)
assert hashlib.sha256((LIB/"co_coverage_20261212/product.py").read_bytes()).hexdigest() == "6d68c1c4f86e663217394e4e5f77d68cdc9825d460f129652a7140b4b9951dcb"
ARMS = ("either_max","either_pc","sharedgini_max","sharedgini_pc")
OLD = (
    ("two_draws_20261212","imagenet50","clean","either_release"),
    ("two_draws_20261212","imagenet50","clean","either_max"),
    ("coverage_margin_20261212","imagenet50","clean","margin_pc"),
    ("coverage_margin_20261212","imagenet50","clean","chance_pc"),
)


def tasks():
    yield from OLD
    for case in CASES:
        for bank in ("imagenet50","byol","simclr"):
            if bank == "imagenet50" and case == "cifar100n":
                continue
            for arm in ("either_pc","sharedgini_pc","sharedgini_max","either_max"):
                if bank == "imagenet50" and arm == "either_max":
                    continue
                yield "new",bank,case,arm


class TwoVote(product.Product):
    def __init__(self, arm):
        assert arm in ARMS
        self.arm = arm
        self.needs_teacher = False

    def score(self, p, margin, ids, arm):
        assert arm == self.arm
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1e-6)
        u = product.binary.chance.uncertainty(p,"chance_margin")
        w = u*(2-u)
        info = dict(mean_u=float(u.mean()),mean_gini=float(w.mean()),prior_fallbacks=self.stats["fallback"])
        if arm.startswith("sharedgini"):
            if arm.endswith("_pc"):
                covered = np.zeros(len(p))
                covered[self.graph[ids].indices] = 1
                s = product.binary.shared.score(self.graph,covered,ids,self.near)
            else:
                s = product.gaussian.share(self.graph,self.state.coverage,ids,self.near)
            w *= s
            info["mean_shared"] = float(s.mean())
        assert np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1 + 1.e-10
        return w,info


def check():
    from scipy.sparse import csr_matrix
    from types import SimpleNamespace
    with contextlib.redirect_stdout(sys.stderr):
        product.check()
    rng = np.random.default_rng(133)
    n = 55
    p = rng.dirichlet(np.ones(7),n)
    p[0] = 1/7
    p[1] = np.eye(7)[0]
    ids = np.array([0,2,4])
    graph = rng.random((n,n)) < .15
    graph = csr_matrix((graph|graph.T|np.eye(n,dtype=bool)).astype(float))
    near = np.array([rng.choice(np.delete(np.arange(n),j),13,replace=False) for j in range(n)])
    covered = np.asarray(graph[ids].sum(0)).ravel().clip(0,1)
    state = SimpleNamespace(values=graph.data,columns=graph.indices,indptr=graph.indptr,coverage=covered)
    out = {}
    margin = product.binary.chance.uncertainty(p,"uherding")
    for arm in ARMS:
        item = TwoVote(arm)
        item.setup_max(state,near)
        out[arm] = item.score(p,margin,ids,arm)[0]
    q,_ = product.binary.chance.project(p,"chance_margin")
    np.testing.assert_allclose(2*(1-(q*q).sum(1)),out["either_max"],atol=1e-12)
    for root in ("either","sharedgini"):
        np.testing.assert_allclose(out[root+"_max"],out[root+"_pc"],atol=1.e-12)
    assert (out["sharedgini_pc"] <= out["either_pc"]+1e-12).all()
    assert out["either_max"][0] == 1 and out["either_max"][1] == 0
    assert len(set(tasks())) == 23


def acquire(bank,case,arm,scope="screen"):
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest() == "d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    import run_regret as core
    core.ROOT,core.ARMS = HERE,ARMS
    core.run(bank,case,arm,scope,external=TwoVote(arm))


if __name__ == "__main__":
    check()
    if len(sys.argv)==1:
        for row in tasks():
            print(*row)
    else:
        index=int(sys.argv[1])
        row=list(tasks())[index]
        assert tuple((HERE/"ambiguity.txt").read_text().splitlines()[index].split()) == row
        if row in OLD:
            extend(index,"ambiguity",OLD)
        else:
            acquire(*row[1:])
