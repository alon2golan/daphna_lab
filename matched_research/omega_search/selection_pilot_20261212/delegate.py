"""Move the vote of a target with no nonself radius edge. No labels enter."""
import numpy as np


def votes(degree, covered, near, restrict=True):
    open_ = ~covered
    isolated = open_ & (degree == 1)
    sources = np.flatnonzero(isolated)
    peers = near[sources]
    good = (open_ & (degree > 1) if restrict else open_)[peers]
    count = good.sum(axis=1)
    weights = open_.astype(np.float64)
    can_move = sources[count > 0]
    weights[can_move] = 0.
    weights += np.bincount(peers[good], weights=np.repeat(1./count[count>0], count[count>0]),
                           minlength=len(degree))
    assert np.isfinite(weights).all() and (weights>=0).all() and not weights[covered].any()
    np.testing.assert_allclose(weights.sum(), open_.sum(), rtol=1e-12)
    return weights, len(can_move)


def check():
    degree = np.array([1,2,2,1,1])
    near = np.array([[1,2],[2,3],[3,4],[0,4],[3,0]])
    initial = np.zeros(5,bool)
    np.testing.assert_allclose(votes(degree, initial, near)[0], [0,1.5,1.5,1,1])
    initial[2] = True
    np.testing.assert_allclose(votes(degree, initial, near)[0], [0,2,0,1,1])
    rng = np.random.default_rng(7)
    for n in (3,18,45):
        for _ in range(8):
            near = np.argsort(rng.random((n,n))+np.eye(n))[:,:min(n-1,13)]
            covered = rng.random(n)<.35
            degree = rng.integers(1,4,n)
            for restricted in (True,False):
                value, moves = votes(degree, covered, near, restricted)
                exact = np.zeros(n)
                number = 0
                for i in range(n):
                    if covered[i]:
                        continue
                    ok = [j for j in near[i] if not covered[j] and (not restricted or degree[j]>1)]
                    if ok and degree[i]==1:
                        exact[ok] += 1/len(ok)
                        number += 1
                    else:
                        exact[i] += 1
                np.testing.assert_allclose(exact,value)
                assert number==moves
    print('Conservation, closed targets, empty recipients and explicit sums passed.',flush=True)


if __name__=='__main__':
    check()
