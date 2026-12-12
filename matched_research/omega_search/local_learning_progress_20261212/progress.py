"""Exact held-out nearest-neighbor gains under uniform half-sampling."""
import numpy as np


def rank_probabilities(m):
    k = m // 2
    if k == 0:
        raise ValueError("At least two other examples are required")
    p = np.zeros(m)
    p[0] = k / m
    for r in range(1, m-k+1):
        p[r] = p[r-1] * (m-r-k+1) / (m-r)
    np.testing.assert_allclose(p.sum(), 1, atol=1e-14, rtol=0)
    return p


def evidence(labeled_kernel, observed):
    observed = np.asarray(observed)
    sim = np.array(labeled_kernel, copy=True)
    assert sim.shape == (len(observed),len(observed))
    np.fill_diagonal(sim, -np.inf)
    ranked = np.argsort(-sim, axis=1, kind="stable")[:, :-1]
    hit = observed[ranked] == observed[:,None]
    half = np.clip(hit @ rank_probabilities(len(observed)-1), 0, 1)
    full = hit[:,0]
    return np.column_stack((full*(1-half), (~full)*half))


def project(sim_to_labeled, values):
    near = np.argsort(-sim_to_labeled, axis=1, kind="stable")[:, :13]
    counts = values[near].sum(axis=1)
    return (1+counts[:,0]) / (1+counts[:,1])


def pool_weights(kernel, ids, known, permuted=False):
    values=evidence(kernel[np.ix_(ids,ids)],known)
    if permuted:
        rng=np.random.default_rng(np.random.SeedSequence([20261212,len(ids)]))
        values=values[rng.permutation(len(ids))]
    weight=np.empty(len(kernel))
    for start in range(0,len(kernel),512):
        block=kernel[ids,start:start+512].T
        weight[start:start+len(block)]=project(block,values)
    assert np.isfinite(weight).all() and (weight>0).all()
    return weight


def check():
    from itertools import combinations, product
    for m in range(2, 10):
        first = [min(s) for s in combinations(range(m), m//2)]
        expected = np.bincount(first, minlength=m)/len(first)
        np.testing.assert_allclose(rank_probabilities(m), expected, rtol=1e-14, atol=1e-14)
    x=np.arange(6, dtype=float)
    sim=np.exp(-(x[:,None]-x)**2)
    y=np.array([0,0,1,1,2,0])
    values=evidence(sim,y)
    for i in range(len(x)):
        peers = np.flatnonzero(np.arange(len(x)) != i)
        f = y[peers[np.argmax(sim[i,peers])]] == y[i]
        pairs = list(combinations(peers, 2))
        hits = np.array([y[s[np.argmax(sim[i,list(s)])]] == y[i] for s in pairs])
        np.testing.assert_allclose(values[i], [f*(1-hits.mean()), (not f)*hits.mean()])
    classes=3
    rate=.35
    ys=np.array([0,0,1,2])
    clean=evidence(sim[:4,:4],ys)
    mean=np.zeros(4)
    for draw in product(range(classes), repeat=4):
        draw=np.asarray(draw)
        changes=(draw!=ys).sum()
        w=evidence(sim[:4,:4],draw)
        mean+=(w[:,0]-w[:,1])*(1-rate)**(4-changes)*(rate/(classes-1))**changes
    np.testing.assert_allclose(mean,(1-classes*rate/(classes-1))**2*(clean[:,0]-clean[:,1]),atol=1e-14)
    np.testing.assert_allclose(project(np.eye(2),np.array([[2,.5],[0,0]])), [2,2])
    ids=np.array([4,2,0,3])
    np.testing.assert_allclose(pool_weights(sim,ids,y[ids]),project(sim[:,ids],evidence(sim[np.ix_(ids,ids)],y[ids])))


if __name__ == "__main__":
    check()
