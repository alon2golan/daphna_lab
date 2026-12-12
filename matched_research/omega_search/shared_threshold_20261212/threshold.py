"""Conditional probability of improving a neighbor at the same coverage level."""
import numpy as np


def rowsum(matrix, floor):
    # Empty rows and zero-length intersections both contribute exactly zero.
    length = np.maximum(matrix.data - np.repeat(floor, np.diff(matrix.indptr)), 0)
    mask = matrix.indptr[1:] > matrix.indptr[:-1]
    total = np.zeros(len(mask), dtype=float)
    if mask.any():
        total[mask] = np.add.reduceat(length, matrix.indptr[:-1][mask], dtype=np.float64)
    return total


def share(edges, coverage, selected, near, binary=False):
    # Edges are center by target. Transpose after dropping non-improving edges.
    active = edges.copy()
    active.data[active.data <= coverage[active.indices]] = 0
    active.eliminate_zeros()
    assert active[selected].nnz == 0
    t = active.T.tocsr()
    t.sort_indices()
    capacity = np.diff(t.indptr) if binary else rowsum(t, coverage)
    common = np.zeros(len(coverage))
    for other in near.T:
        upper = t.minimum(t[other])
        if binary:
            common += np.diff(upper.indptr)
        else:
            common += rowsum(upper, np.maximum(coverage, coverage[other]))
    w = np.divide(common, near.shape[1]*capacity, out=np.zeros_like(common), where=capacity > 0)
    assert np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1+1e-10
    if not w.any():
        w.fill(1.)
    return w


def check():
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(704)
    for n in (7, 23):
        z = rng.normal(size=(n, 2))
        d = ((z[:, None] - z[None, :])**2).sum(2)
        near = np.argsort(d + np.eye(n)*1e10, axis=1)[:, :3]
        for K in (np.exp(-d/4), (d < 2).astype(float), np.ones((n,n))):
            for selected in ([0], [0, 2], list(range(n))):
                c = K[selected].max(0)
                edges = csr_matrix(K)
                result = share(edges, c, selected, near)
                expected = np.zeros(n)
                for j in range(n):
                    # Enumerate every interval where the binary coverage graph is constant.
                    for i in range(n):
                        if K[i,j] <= c[j]:
                            continue
                        levels = sorted({c[j], K[i,j], *(v for t in near[j] for v in
                                        (c[t], K[i,t]) if c[j] < v < K[i,j])})
                        for a,b in zip(levels, levels[1:]):
                            expected[j] += (b-a) * np.mean([(c[t] < b <= K[i,t]) for t in near[j]])
                    if expected[j]:
                        expected[j] /= np.maximum(K[:,j]-c[j],0).sum()
                np.testing.assert_allclose(result, expected if expected.any() else 1, atol=1e-12)
                counts = share(edges, c, selected, near, binary=True)
                useful = K > c
                actual = np.array([np.mean([useful[useful[:,j],t].mean() for t in near[j]])
                                   if useful[:,j].any() else 0.0 for j in range(n)])
                np.testing.assert_allclose(counts, actual if actual.any() else 1, atol=1e-12)
                if np.array_equal(K, K.astype(bool)):
                    np.testing.assert_array_equal(counts, result)
    print("Exhaustive threshold, binary reduction and empty-gain checks passed.")


if __name__ == "__main__":
    check()
