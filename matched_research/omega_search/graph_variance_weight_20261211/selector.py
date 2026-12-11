"""Graph variance reduction as a target weight in unchanged greedy coverage."""
import heapq

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import eigsh


def normalized_graph(kernel, neighbors=50):
    """The original Gaussian similarity is monotone in cosine for unit features."""
    size = len(kernel)
    columns = np.empty((size, neighbors), dtype=np.int32)
    values = np.empty((size, neighbors), dtype=np.float64)
    for start in range(0, size, 64):
        slab = kernel[start:start + 64].copy()
        local = np.arange(len(slab))
        slab[local, start + local] = -np.inf
        thresholds = np.partition(slab, size - neighbors, axis=1)[:, size - neighbors]
        for row, (scores, threshold) in enumerate(zip(slab, thresholds), start):
            closer = np.flatnonzero(scores > threshold)
            ties = np.flatnonzero(scores == threshold)[:neighbors - len(closer)]
            ids = np.concatenate([closer, ties])
            columns[row] = ids
            cosine = 1 + .5 * np.log(scores[ids].astype(np.float64))
            values[row] = np.maximum(cosine, 0) ** 3
    index = np.arange(0, (size + 1) * neighbors, neighbors)
    directed = sparse.csr_matrix((values.ravel(), columns.ravel(), index), shape=(size, size))
    symmetric = directed + directed.T
    degrees = np.asarray(symmetric.sum(axis=1)).ravel()
    if np.any(degrees <= 0) or np.any(symmetric.diagonal()):
        raise ValueError("Graph contains isolated points or a self-edge")
    norm = sparse.diags(1 / np.sqrt(degrees))
    return (norm @ symmetric @ norm).tocsr()


def coordinates(graph, classes):
    start = np.random.default_rng(0).normal(size=graph.shape[0])
    eigen, vectors = eigsh(graph, k=classes + 1, which="LA", v0=start, tol=1e-7)
    index = np.argsort(-eigen)
    eigen = eigen[index]
    basis = np.ascontiguousarray(vectors[:, index[:classes]])
    residual = np.linalg.norm(graph @ basis - basis * eigen[:classes], axis=0).max()
    np.testing.assert_allclose(basis.T @ basis, np.eye(classes), rtol=0, atol=1e-8)
    if residual > 1e-5 or abs(eigen[0] - 1) > 1e-6:
        raise ValueError(f"Invalid graph eigenbasis, leading value {eigen[0]}, residual {residual}")
    if eigen[-2] - eigen[-1] < 1e-9:
        raise ValueError("Graph rank truncation falls inside a tied eigenspace")
    return basis * np.sqrt(len(basis) / classes), dict(leading=float(eigen[0]),
        last=float(eigen[-2]), next_value=float(eigen[-1]), max_residual=float(residual))


def transformed(phi, selected):
    history = phi[np.asarray(selected, dtype=int)]
    precision = np.eye(phi.shape[1]) + history.T @ history
    return np.ascontiguousarray(cho_solve(cho_factor(precision), phi.T).T)


def weights(phi, posterior):
    variance = np.einsum("ij,ij->i", phi, posterior)
    squared = np.einsum("ij,ij->i", posterior, posterior)
    result = squared / (1 + variance)
    if not np.isfinite(result).all() or np.any(variance < -1e-8):
        raise ValueError("Invalid posterior variance")
    return result


def direct_order(phi, budget):
    selected = []
    posterior = phi.copy()
    used = np.zeros(len(phi), bool)
    for step in range(budget):
        if step and step % 100 == 0:
            checked = transformed(phi, selected)
            np.testing.assert_allclose(posterior, checked, atol=2e-9, rtol=1e-7)
            posterior = checked
        score = weights(phi, posterior)
        score[used] = -np.inf
        pick = int(score.argmax())
        selected.append(pick)
        used[pick] = True
        col = posterior[pick].copy()
        cov = posterior @ phi[pick]
        coefficient = cov / (1 + cov[pick])
        posterior -= coefficient[:, None] * col
    return np.asarray(selected)


def positive_edges(kernel, covered):
    """Drop edges that can never give another gain after the first batch."""
    blocks = []
    for start in range(0, len(kernel), 96):
        slab = kernel[start:start + 96]
        rows, cols = np.nonzero(slab > covered)
        blocks.append(sparse.csr_matrix((slab[rows, cols], (rows, cols)), shape=slab.shape))
    return sparse.vstack(blocks, format="csr")


def gaussian_batch(kernel, covered, selected, weight, count):
    """Exact lazy greedy within a batch. Rebuild bounds whenever weights change."""
    n = len(weight)
    sparse_input = sparse.isspmatrix_csr(kernel)

    def row_gain(row):
        if sparse_input:
            sl = slice(kernel.indptr[row], kernel.indptr[row + 1])
            ids = kernel.indices[sl]
            delta = np.maximum(kernel.data[sl].astype(np.float64) - covered[ids], 0.)
            return np.dot(delta, weight[ids])
        delta = np.maximum(kernel[row].astype(np.float64) - covered, 0.)
        return np.dot(delta, weight)

    available = np.ones(n, bool)
    available[selected] = False
    heap = [(-row_gain(i), int(i), 0) for i in np.flatnonzero(available)]
    heapq.heapify(heap)
    batch = []
    for step in range(count):
        while True:
            _, row, last = heapq.heappop(heap)
            if last == step:
                break
            heapq.heappush(heap, (-row_gain(row), row, step))
        if sparse_input:
            sl = slice(kernel.indptr[row], kernel.indptr[row + 1])
            ids = kernel.indices[sl]
            covered[ids] = np.maximum(covered[ids], kernel.data[sl])
        else:
            np.maximum(covered, kernel[row], out=covered)
        batch.append(row)
    return batch


def greedy_trajectory(kernel, weight_for, budget, batch_size=100):
    selected = []
    covered = np.zeros(kernel.shape[1])
    edges = kernel
    for start in range(0, budget, batch_size):
        score = weight_for(selected)
        selected.extend(gaussian_batch(edges, covered, selected, score, min(batch_size, budget-start)))
        if start == 0 and budget > batch_size:
            edges = positive_edges(kernel, covered)
    return np.asarray(selected)


def gaussian_order(kernel, phi, budget, first_ref, batch_size=100):
    unit = np.ones(len(phi))
    replay = greedy_trajectory(kernel, lambda selected: unit, len(first_ref), batch_size)
    np.testing.assert_array_equal(replay, first_ref)
    print("Verified ordered unit-MaxHerding replay through", len(replay), flush=True)
    return greedy_trajectory(kernel, lambda selected: weights(phi, transformed(phi, selected)), budget, batch_size)


def self_check():
    rng = np.random.default_rng(31)
    phi = rng.normal(size=(29, 5))
    for selected in ([], [1, 3, 5]):
        precision = np.eye(5) + phi[selected].T @ phi[selected]
        original = np.trace(np.linalg.inv(precision))
        expected = [original - np.trace(np.linalg.inv(precision + np.outer(row, row))) for row in phi]
        np.testing.assert_allclose(weights(phi, transformed(phi, selected)), expected, atol=1e-10)
    direct = []
    for _ in range(12):
        gains = weights(phi, transformed(phi, direct))
        gains[direct] = -np.inf
        direct.append(gains.argmax())
    np.testing.assert_array_equal(direct_order(phi, 12), direct)
    for kernel in (rng.random((29, 29)).astype(np.float32), rng.integers(0, 4, (29, 29)).astype(np.float32)):
        old = np.zeros(29)
        current = np.zeros(29)
        seq = []
        sparse_edges = None
        for _ in range(3):
            w = weights(phi, transformed(phi, seq))
            picked = []
            for _ in range(5):
                score = np.maximum(kernel - current, 0.) @ w
                score[seq + picked] = -np.inf
                best = int(score.argmax())
                picked.append(best)
                np.maximum(current, kernel[best], out=current)
            result = gaussian_batch(kernel if sparse_edges is None else sparse_edges, old, seq, w, 5)
            np.testing.assert_array_equal(picked, result)
            np.testing.assert_array_equal(current, old)
            seq.extend(picked)
            if sparse_edges is None:
                sparse_edges = positive_edges(kernel, old)
    z = rng.uniform(.1, 1, size=(39, 5))
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    z[1] = z[0]
    raw = np.exp(-np.sum((z[:, None] - z[None, :]) ** 2, axis=2))
    graph = normalized_graph(raw, 6)
    expected = np.zeros_like(raw)
    for j in range(len(z)):
        ids = sorted((i for i in range(len(z)) if i != j), key=lambda i:(-raw[j, i], i))[:6]
        expected[j, ids] = np.maximum(z[ids] @ z[j], 0) ** 3
    expected = expected + expected.T
    degree = np.sqrt(expected.sum(axis=1))
    np.testing.assert_allclose(graph.toarray(), expected / np.outer(degree, degree), atol=1e-12)
    basis, _ = coordinates(graph, 5)
    np.testing.assert_allclose(basis.T @ basis, np.eye(5)*len(z)/5, atol=1e-8)
    print("Verified graph ties, variance formula, posterior updates and weighted dense/sparse greedy", flush=True)


if __name__ == "__main__":
    self_check()
