"""Exact closest-bootstrap-label distributions across two frozen embeddings."""
from itertools import product

import numpy as np


def nearest_distribution(similarities, observed, mass, classes):
    # Similarities are targets x purchases in purchase order. Stable sorting
    # preserves the first purchase when a stored similarity is exactly equal.
    ranks = np.argsort(-similarities, axis=1, kind="stable")
    keep = mass != 0.0
    labels = observed[ranks[:, keep]]
    target = classes * np.arange(len(labels))[:, None] + labels
    weights = np.broadcast_to(mass[keep], target.shape)
    return np.bincount(target.ravel(), weights=weights.ravel(), minlength=len(labels)*classes).reshape(len(labels), classes)


def view_bonus(byol, barlow, purchased, observed, between, classes=100):
    observed = np.asarray(observed, dtype=np.int64)
    m = len(purchased)
    if m == 0 or m != len(observed) or np.any((observed < 0) | (observed >= classes)):
        raise ValueError("Each purchase requires one observed class")
    mass = -np.diff((np.arange(m, -1, -1, dtype=np.float64) / m)**m)
    np.testing.assert_allclose(mass.sum(), 1.0, rtol=0, atol=1e-14)
    first, second = byol[purchased], barlow[purchased]
    out = np.empty(first.shape[1], dtype=float)
    for start in range(0, len(out), 512):
        block = slice(start, start+512)
        p = nearest_distribution(first[:, block].T, observed, mass, classes)
        q = nearest_distribution(second[:, block].T, observed, mass, classes)
        np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=2e-14)
        np.testing.assert_allclose(q.sum(axis=1), 1, rtol=0, atol=2e-14)
        disagreement = 0.5 * np.square(p-q).sum(axis=1)
        ambiguity = 1 - 0.5 * (np.square(p) + np.square(q)).sum(axis=1)
        np.testing.assert_allclose(disagreement+ambiguity, 1-(p*q).sum(axis=1), rtol=0, atol=2e-14)
        result = disagreement if between else ambiguity
        if np.any((result < -2e-14) | (result > 1+2e-14)):
            raise ValueError("Invalid disagreement or ambiguity probability")
        out[block] = np.clip(result, 0, 1)
    return out


def check_identities():
    # All 27 resamples give an independent check of closest-rank mass and ties.
    observed = np.array([0, 1, 1])
    first = np.array([[1., .4, .7], [1., .8, .1], [.2, .2, .5]])
    second = first[::-1]
    purchased = np.arange(3)
    def enumerate_draws(scores):
        expected = np.zeros((3,2))
        for draw in product(range(3), repeat=3):
            available = sorted(set(draw))
            winner = np.asarray(available)[np.argmax(scores[available], axis=0)]
            expected[np.arange(3), observed[winner]] += 1/27
        return expected
    p, q = enumerate_draws(first), enumerate_draws(second)
    d = view_bonus(first, second, purchased, observed, True, 2)
    a = view_bonus(first, second, purchased, observed, False, 2)
    np.testing.assert_allclose(d, .5*np.square(p-q).sum(axis=1), atol=1e-15)
    np.testing.assert_allclose(a, 1-.5*(p*p+q*q).sum(axis=1), atol=1e-15)
    np.testing.assert_array_equal(view_bonus(first, first, purchased, observed, True, 2), np.zeros(3))
