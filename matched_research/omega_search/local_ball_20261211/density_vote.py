"""MaxHerding on the unit masses moved one step toward local density peaks."""
import numpy as np

from local_ball import _batch


def target_weights(matrix, graph):
    n = len(matrix)
    if matrix.shape != (n, n) or graph.shape != (n, n):
        raise ValueError("Mismatched kernel and ball graph")
    graph = graph.tocsr(copy=False)
    if not graph.has_canonical_format:
        graph = graph.copy()
        graph.sum_duplicates()
        graph.sort_indices()
    if not np.all(graph.diagonal()) or not np.all(graph.data):
        raise ValueError("Expected nonempty radius edges including self")
    degree = np.diff(graph.indptr)
    representative = np.arange(n)
    for t in range(n):
        neighbors = graph.indices[graph.indptr[t]:graph.indptr[t+1]]
        d = degree[neighbors]
        peak = d.max()
        if peak > degree[t]:
            densest = neighbors[d == peak]
            # Canonical CSR columns are sorted, so equal similarities use lowest ID.
            representative[t] = densest[np.argmax(matrix[t, densest])]
    return np.bincount(representative, minlength=n).astype(float)


def select_order(matrix, graph, batch_size=100, max_budget=1400):
    n = len(matrix)
    if not 0 < max_budget <= n or batch_size < 1:
        raise ValueError("Invalid acquisition budget")
    weights = target_weights(matrix, graph)
    coverage = np.zeros(n, dtype=float)
    chosen = np.zeros(n, dtype=bool)
    order = []
    while len(order) < max_budget:
        size = min(batch_size, max_budget - len(order))
        order.extend(_batch(matrix, coverage, chosen, weights, size))
        print(f"Selected {len(order)} of {max_budget}", flush=True)
    return np.asarray(order, dtype=np.int64)
