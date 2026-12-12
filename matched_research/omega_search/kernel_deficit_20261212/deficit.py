"""Estimate whether random labeling would better represent each target."""
from itertools import combinations
import numpy as np


def moments(kernel, block=128):
    n = len(kernel)
    sums, squares = np.zeros(n), np.zeros(n)
    row_means = np.empty(n)
    for start in range(0, n, block):
        ids = slice(start, start + block)
        a = np.array(kernel[ids], dtype=np.float64, copy=True)
        row_means[ids] = a.mean(axis=1)
        a -= row_means[ids, None]
        sums += a.sum(axis=0)
        squares += np.einsum('ij,ij->j', a, a)
    mu = sums/n
    return row_means, mu, np.maximum(squares/n - mu*mu, 0.)


def vote(state, seen, m, reverse=False):
    _, mu, variance = state
    n = len(mu)
    if not m:
        return np.ones(n)
    deficit = mu - seen/m
    v = (n-m)*variance/(m*(n-1))
    shift = np.divide(deficit*abs(deficit), deficit**2+v, out=np.zeros_like(mu), where=v>0)
    omega = 1 - shift if reverse else 1 + shift
    assert np.isfinite(omega).all() and omega.min() >= 0 and omega.max() <= 2
    return omega


def update(kernel, state, seen, batch):
    seen += (kernel[batch].astype(np.float64) - state[0][batch, None]).sum(axis=0)


def check():
    z = np.random.default_rng(523).normal(size=(8, 3))
    K = np.exp(-np.sum((z[:, None] - z[None, :])**2,axis=2)/4)
    state = moments(K, 3)
    a = K - K.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(state[1], a.mean(0))
    np.testing.assert_allclose(state[2], a.var(0))
    np.testing.assert_array_equal(vote(state, np.zeros(8), 0), np.ones(8))
    for m in (1, 2, 4, 7):
        combinations_m = list(combinations(range(8), m))
        means = a[np.array(combinations_m)].mean(axis=1)
        np.testing.assert_allclose(means.var(0), (8-m)*state[2]/(7*m))
        for ids, actual in zip(combinations_m, means):
            seen = np.zeros(8)
            update(K, state, seen, list(ids))
            np.testing.assert_allclose(seen/m, actual)
            weights = vote(state, seen, m)
            np.testing.assert_allclose(weights + vote(state, seen, m, True), 2)
            probability = np.where(actual < state[1], (means>actual).mean(0), (means<actual).mean(0))
            assert (abs(weights-1) <= probability+1e-10).all()
    np.testing.assert_allclose(vote(moments(np.ones((5,5))),np.zeros(5),2),1)
    print("Exhaustive subset, bound, reflection and zero-variance checks passed.")


if __name__ == "__main__":
    check()
