"""Construct voter-by-representative graphs with an identical total link count."""
import numpy as np
from scipy.sparse import csr_matrix

from neighborhood import strongest_edges
from neighbors import nearest_other


def neighborhood_graphs(kernel, k):
    n = len(kernel)
    extra = n * (k - 1)
    if kernel.shape != (n, n) or not 1 <= k < n or extra % 2:
        raise ValueError("A simple symmetric graph with the requested number of links must exist")
    coordinates = np.arange(n, dtype=np.int32)
    columns = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, 128):
        block = np.array(kernel[start:start + 128], copy=True)
        for offset, scores in enumerate(block):
            t = start + offset
            columns[t] = np.r_[t, nearest_other(scores, k - 1, t)]
    voter = np.repeat(coordinates, k)
    units = np.ones(n * k, dtype=np.int8)
    local = csr_matrix((units, (voter, columns.ravel())), shape=(n, n))

    rows, cols, values, _ = strongest_edges(kernel, {n * k})
    upper = rows < cols
    left, right, similarities = rows[upper], cols[upper], values[upper]
    if len(left) < extra // 2:
        raise ValueError("Missing upper-triangular pairs at the full-matrix cutoff")
    ordered = np.lexsort((right, left, -similarities))[:extra // 2]
    left, right = left[ordered], right[ordered]
    rows, cols = np.r_[coordinates, left, right], np.r_[coordinates, right, left]
    global_graph = csr_matrix((units, (rows, cols)), shape=(n, n))
    for graph in (local, global_graph):
        if graph.nnz != n * k or np.any(graph.diagonal() != 1):
            raise ValueError("Invalid link count or missing self-representation")
    np.testing.assert_array_equal(local.getnnz(axis=1), np.full(n, k))
    return local, global_graph
