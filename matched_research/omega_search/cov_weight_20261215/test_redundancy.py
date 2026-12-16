"""Compare one-pass target updates and lazy greedy selection to a dense calculation."""
import itertools
import numpy as np
from scipy.sparse import csr_matrix
from redundancy import RULES, Discount, cover


def direct(k, z, rule, n):
    chosen = []
    overlap = np.square(z @ z.T)
    for _ in range(n):
        prior = k[chosen]
        p = overlap[chosen]
        best = prior.max(axis=0, initial=0)
        r = np.zeros(len(z))
        if rule == 'skip_owner' and chosen:
            r = p[prior.argmax(axis=0), np.arange(len(z))] * (best > 0)
        elif rule == 'skip_largest':
            r = p.max(axis=0, initial=0)
        elif rule == 'repeats':
            r = 1 - np.prod(1-p, axis=0)
        w = np.rint(100000/(1+p.sum(axis=0)-r)).astype(np.int64)
        gains = np.maximum(k-best, 0) @ w
        gains[chosen] = -1
        chosen.append(gains.argmax())
    return chosen


def test():
    rng = np.random.default_rng(61216)
    for i in range(12):
        n = 40
        k = rng.integers(0, 4, size=(n,n))
        k[rng.random(k.shape) < .72] = 0
        np.fill_diagonal(k, 5)
        z = rng.standard_normal((n, 6))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        if i % 2:
            z[:4] = z[-1]
        sparse = csr_matrix(k)
        for rule in ['now3', *RULES]:
            ids = cover(sparse, z, rule, count=Discount(sparse, z, rule), limit=32)
            np.testing.assert_array_equal(ids, direct(k, z, rule, 32))
    p = np.array([.2,.7,.5,.83])
    expectation = 0.
    for mask in itertools.product([0,1], repeat=len(p)):
        expectation += np.where(mask, p, 1-p).prod() * max(0, sum(mask)-1)
    np.testing.assert_allclose(expectation, p.sum()-1+(1-p).prod())
    print('All 48 dense selector comparisons and Bernoulli enumeration passed')


if __name__ == '__main__':
    test()
