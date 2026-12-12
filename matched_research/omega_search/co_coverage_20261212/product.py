"""Test the same co-coverage product with binary and Gaussian similarities."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
LIB = HERE.parent
ARMS = ("joint_max","rawjoint_pc","rawjoint_max","cross_pc","cross_max")


def load(path, name, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


binary = load(LIB/"coverage_margin_20261212/cover.py", "binary",
              "39b441c1062e67a92d7a00d403bc6f5789793110b60cd5bad526ede894eefd75")
gaussian = load(LIB/"shared_threshold_20261212/threshold.py", "gaussian",
                "6539e3216981651b8dd0444f6bd76b2c83fb5a33bf4810692d1a9e48d74a3b15")
if not (HERE/"regret.py").exists():
    sys.path.insert(0, str(LIB/"prototype_regret_20261212"))
import regret


class Product(binary.Cover):
    def __init__(self, arm):
        assert arm in ARMS
        self.needs_teacher = arm.startswith("cross_")
        self.arm = arm

    def setup_max(self, state, near):
        self.near = near
        self.state = state
        self.graph = csr_matrix((state.values,state.columns,state.indptr),shape=(len(near),len(near)))
        self.stats = {"fallback":0}

    def score(self,p,margin,ids,arm,votes=None):
        assert self.arm == arm and self.needs_teacher == (votes is not None)
        np.testing.assert_allclose(binary.chance.uncertainty(p,"uherding"),margin,atol=1e-6)
        if arm.endswith("_pc"):
            covered = np.zeros(len(p))
            covered[self.graph[ids].indices] = 1
            shared = binary.shared.score(self.graph,covered,ids,self.near)
        else:
            shared = gaussian.share(self.graph,self.state.coverage,ids,self.near)
        if self.needs_teacher:
            weight,_ = regret.score(p,votes,arm.replace("cross","regret"))
        elif arm.startswith("rawjoint"):
            weight = margin
        else:
            weight = binary.chance.uncertainty(p,"chance_margin")
        w = shared * weight
        assert np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1+1e-7
        return w,dict(mean_shared=float(shared.mean()),mean_factor=float(weight.mean()),
                      prior_fallbacks=self.stats["fallback"])


def check():
    import types
    binary.check()
    gaussian.check()
    regret.check()
    n=53
    rng=np.random.default_rng(20261212)
    g=rng.random((n,n)) < .04
    g=g | g.T | np.eye(n,dtype=bool)
    ids=np.array([1,3,4])
    near=np.array([rng.choice(np.delete(np.arange(n),j),13,replace=False) for j in range(n)])
    covered=g[ids].any(0).astype(float)
    sparse=csr_matrix(g.astype(float))
    state=types.SimpleNamespace(coverage=covered,values=sparse.data,columns=sparse.indices,indptr=sparse.indptr)
    v=rng.integers(0,6,(n,13))
    p=rng.dirichlet(np.ones(6),n)
    margin=binary.chance.uncertainty(p,"uherding")
    old=binary.Cover()
    old.graph,old.near,old.stats=csr_matrix(g.astype(np.uint8)),near,{"fallback":0}
    out={}
    for arm in ARMS:
        sel=Product(arm)
        sel.setup_max(state,near)
        if arm.endswith("_pc"):
            sel.graph=old.graph
        out[arm]=sel.score(p,margin,ids,arm,v if sel.needs_teacher else None)[0]
    np.testing.assert_allclose(out["joint_max"],old.score(p,margin,ids,"joint_pc")[0],rtol=0,atol=1e-10)
    for base in ("rawjoint","cross"):
        np.testing.assert_allclose(out[base+"_max"],out[base+"_pc"],rtol=0,atol=1e-10)
    assert not np.allclose(out["cross_pc"],out["rawjoint_pc"])
    return True


if __name__=="__main__":
    check()
    if len(sys.argv)>1:
        import run_regret as core
        core.ROOT,core.ARMS=HERE,ARMS
        core.run(*sys.argv[1:],external=Product(sys.argv[3]))
    else:
        print("All three product rules reduce to the matched binary equations")
