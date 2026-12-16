"""Exhaustively check combinatorics, greedy choices, original orders and mass identity."""
from itertools import combinations
from pathlib import Path
import tempfile
import numpy as np
from scipy.sparse import csr_matrix

import closer
import max_weight
from two_chances import chance, pick, lock
from ball_share import residuals, weights, lock as lock_share
from margin_shape import shape, lock as lock_shape
import view_split


def probability():
    for d in range(1,13):
        for m in range(d+1):
            if d==1 and m==0:continue
            q=chance(np.array([d]),np.array([m]),np.array([m<d]))
            pairs=list(combinations(range(d),2))
            expected=np.mean([i<m and j<m for i,j in pairs]) if pairs else 1.
            np.testing.assert_allclose(q,expected,atol=1.e-13)


def brute():
    rng=np.random.default_rng(697)
    x=rng.normal(size=(800,7))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    sim=x@x.T
    graph=sim>.83
    ids=np.arange(100)
    g=csr_matrix(graph)
    thresholds=np.full(len(x),-np.inf)
    closer.update(g,sim[graph],thresholds,ids)
    w=rng.integers(0,14,len(x),dtype=np.int64)
    for rule in ('two_chances','uncovered_only'):
        fn=pick(rule,ids)
        got=fn(g,sim[graph],thresholds,ids,w,None)
        if rule=='two_chances':
            valid=graph&(sim>thresholds[None,:])
            factor=[]
            for j in range(len(x)):
                neighbors=np.flatnonzero(graph[:,j])
                opts=list(combinations(neighbors,2))
                factor.append(np.mean([valid[a,j] and valid[b,j] for a,b in opts]) if opts else 1.)
            weight=np.rint(w*np.asarray(factor)*100000).astype(np.int64)
        else:
            valid=graph&~np.isfinite(thresholds[None,:])
            weight=w.copy()
        valid[:,ids]=False
        expected=[]
        for _ in range(100):
            score=valid@weight
            if score.max()==0:
                weight=np.ones(len(w),dtype=np.int64)
                score=valid@weight
            i=score.argmax()
            assert score[i]>0
            expected.append(i)
            valid[:,valid[i].copy()]=False
        np.testing.assert_array_equal(got,expected)


def supply():
    rng=np.random.default_rng(787)
    a=rng.uniform(.01,.43,(80,80)).astype(np.float32)
    k=a+a.T
    np.fill_diagonal(k,1)
    z=[2,9,28]
    with tempfile.TemporaryDirectory() as folder:
        from selector import prepare
        p=Path(folder)
        prepare(k,np.array(z),p)
        engine=max_weight.Continuation(p)
        for n in [2,4,7]:
            seen=k[z].max(0).astype(float)
            delta=np.maximum(k-seen,0)
            delta[z]=0
            s=residuals(engine)
            np.testing.assert_allclose(s,delta.sum(axis=0),atol=1.e-12)
            total=rng.integers(1,800,size=len(k))
            w=weights(total,s)
            np.testing.assert_allclose((delta*w).sum(0),np.where(s>0,total,0))
            selected,gain=engine.query(w,n)
            for i,g in zip(selected,gain):
                raw=(np.maximum(k-k[z].max(0).astype(float),0)*w).sum(1)
                assert raw.argmax()==i
                np.testing.assert_allclose(raw[i],g,atol=1.e-12)
                z.append(i)


def feature_split():
    rng=np.random.default_rng(23)
    z=np.eye(7).repeat(6,axis=0)
    x=rng.normal(size=(42,9))
    residual,prediction=view_split.split(z,x)
    means=x.reshape(7,6,9).mean(axis=1).repeat(6,axis=0)
    np.testing.assert_allclose(prediction,means,atol=1.e-12)
    np.testing.assert_allclose(z.T@residual,0.,atol=1.e-12)
    np.testing.assert_allclose(prediction+residual,x,atol=1.e-12)
    view_split.lock('view_split',view_split.ARMS)


if __name__=='__main__':
    feature_split()
    values=np.array([0.,.4,1.])
    np.testing.assert_allclose(shape(values,'consensus'),values)
    np.testing.assert_allclose(shape(values,'both_tests'),[0.,.16,1.])
    np.testing.assert_allclose(shape(values,'either_test'),[0.,.64,1.])
    lock_shape()
    probability()
    brute()
    supply()
    lock()
    lock_share()
    print('Verified exact pair counts, both ProbCover selectors, Gaussian totals and dense greedy parity')
