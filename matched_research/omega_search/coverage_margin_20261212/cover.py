"""The background-adjusted selection weight, with the original ProbCover greedy loop."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
METHODS=('chance_pc','margin_pc','joint_pc')


def pinned(path,digest,name):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


chance=pinned(LIB/'chance_margin_20261212/weights.py','772bdda5b3726adf22c7062b0240dc42d4877c27f48457026691c8149c07eb3a','background')
shared=pinned(LIB/'shared_replacements_20261212/weight.py','fae4b8ae74cd1ac254088824aed9a123a6d6c34823b0880aa53ab7bd9e28dfc7','co_cover')
ball=pinned(LIB/'shared_replacements_20261212/ball_vote.py','a649898a1bbde25f3d7dfc34ce046f1ee1edd930cc123f8cb30affcc566ae7a0','ball_counts')


class Cover:
    def setup(self,pc,edges,near):
        self.near=near
        n=len(near)
        self.graph=csr_matrix((np.ones(edges.shape[1],np.uint8),(edges[0],edges[1])),shape=(n,n))
        assert self.graph.diagonal().all() and self.graph.data.max()==1
        weighted,self.stats=ball.probcover_weighted(pc.PUB/'sources/prob_cover.py')
        return weighted

    def score(self,p,margin,ids,arm):
        assert arm in METHODS
        u=chance.uncertainty(p,'chance_margin')
        np.testing.assert_allclose(chance.uncertainty(p,'uherding'),margin,atol=1e-6)
        w=margin.copy() if arm=='margin_pc' else u.copy()
        if arm=='joint_pc':
            coverage=np.zeros(len(p))
            coverage[self.graph[ids].indices]=1
            w*=shared.score(self.graph,coverage,ids,self.near)
        assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1+1e-8
        return w,dict(mean_u=float(u.mean()),mean_margin=float(margin.mean()),prior_fallbacks=self.stats['fallback'])


def check():
    chance.check()
    shared.check()
    rng=np.random.default_rng(37)
    n=28
    a=rng.random((n,n))<.23
    g=a|a.T|np.eye(n,dtype=bool)
    c=Cover()
    c.near=np.array([rng.choice(np.delete(np.arange(n),j),13,replace=False) for j in range(n)])
    c.graph=csr_matrix(g.astype(np.uint8))
    c.stats={'fallback':0}
    p=rng.dirichlet(np.ones(9),n)
    ids=np.array([1,5])
    margin=chance.uncertainty(p,'uherding')
    w=c.score(p,margin,ids,'joint_pc')[0]
    common=g.copy()
    common[:,g[ids].any(0)]=False
    result=[]
    for j,neighbors in enumerate(c.near):
        centers=np.flatnonzero(common[:,j])
        result.append(common[centers][:,neighbors].mean() if len(centers) else 0.)
    np.testing.assert_allclose(w,np.array(result)*c.score(p,margin,ids,'chance_pc')[0])
    np.testing.assert_array_equal(c.score(p,margin,ids,'margin_pc')[0],margin)


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        if not (HERE/'run_regret.py').is_file():
            sys.path.insert(0,str(LIB/'prototype_regret_20261212'))
        import run_regret as core
        core.ROOT,core.ARMS=HERE,METHODS
        core.run(*sys.argv[1:],external=Cover())
    else:print('Verified original margin, correction, intersections and joint gains')
