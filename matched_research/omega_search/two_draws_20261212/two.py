"""Two scalar transformations inside the original full and released selector implementations."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
sys.path.insert(0,str(LIB/"coverage_margin_20261212"))
from cover import pinned, chance
sys.path.pop(0)
METHODS=("either_max","both_max","either_release","both_release")


def weight(u,arm):
    assert arm in METHODS
    assert np.isfinite(u).all() and u.min()>=0 and u.max()<=1
    return u*u if arm.startswith("both") else u*(2-u)


def check():
    chance.check()
    rng=np.random.default_rng(1204)
    p=rng.dirichlet(np.ones(50),130)
    u=chance.uncertainty(p,"chance_margin")
    v=chance.uncertainty(.6*p+.4/50,"chance_margin")
    q,_=chance.project(p,"chance_margin")
    np.testing.assert_allclose(weight(u,"either_max"),2*(1-(q*q).sum(1)))
    for arm in METHODS:
        np.testing.assert_allclose(weight(u,arm),weight(v,arm))
        a=weight(np.linspace(0,1,501),arm)
        assert np.all(np.diff(a)>0) and a[0]==0 and a[-1]==1
    assert weight(np.array([.4,.4]),"either_release").sum()>weight(np.array([.9]),"either_release")[0]
    return True


class Full:
    def setup_max(self,state,nn):
        self.n=len(nn)

    def score(self,p,margin,ids,arm):
        assert len(p)==self.n
        np.testing.assert_allclose(chance.uncertainty(p,"uherding"),margin,atol=1e-6)
        u=chance.uncertainty(p,"chance_margin")
        return weight(u,arm),dict(mean_linear=float(u.mean()))


def run(arm,stage):
    assert arm in METHODS and stage in ("screen","full")
    if arm.endswith("_max"):
        import run_regret as core
        core.ROOT,core.ARMS=HERE,METHODS
        core.run("imagenet50","clean",arm,stage,external=Full())
        return
    release=pinned(LIB/"coverage_margin_20261212/release.py",
                   "4fa808fdef4264976c6a0daa0cfd1264dd069c5769912aadea7bf129ecf39fdb","released")
    prior=LIB/"classifier_leverage_20261212"
    sys.path[:]=[str(prior)]+[p for p in sys.path if Path(p or ".").resolve()!=HERE]
    lab=pinned(prior/"study.py","b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb","released_base")
    def transformed(p,method):
        u=chance.uncertainty(p,method)
        return u if method=="uherding" else weight(u,arm)
    def selector(base,method,trace):
        assert method in (arm,"paired_margin","identity_probe")
        return release.replace(base,"released_chance" if method==arm else method,trace)
    release.lab=lab
    release.chance=SimpleNamespace(uncertainty=transformed)
    lab.ROOT,lab.METHODS,lab.changed_selector=HERE,METHODS,selector
    if stage=="screen":
        lab.Experiment("imagenet50","clean").run(arm)
    lab.fit("imagenet50","clean",arm,stage)


if __name__=="__main__":
    print("Checked both formulas, monotonicity, binary Gini and common background",check(),flush=True)
    if len(sys.argv)>1:run(METHODS[int(sys.argv[1])],sys.argv[2])
