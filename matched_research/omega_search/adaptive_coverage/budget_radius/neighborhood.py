"""Exact high-similarity edges and the uncovered weights they induce."""
import numpy as np


def edge_counts(size, purchased_counts):
    if any(m <= 0 or m >= size for m in purchased_counts):
        raise ValueError("A nonempty strict subset must already be purchased")
    return {m: int(np.floor(size*size/m + 0.5)) for m in purchased_counts}


def strongest_edges(kernel, counts, block_rows=128):
    """Find exact global order statistics without copying the full dense matrix."""
    n = len(kernel)
    if kernel.shape != (n, n) or min(counts) < n or max(counts) > n*n:
        raise ValueError("Invalid neighbor edge counts or kernel size")
    # The sample only sets a provisional storage threshold. All entries above
    # it are enumerated and all final ranks are computed on the complete pool.
    sample_rows = np.linspace(0, n-1, min(128, n), dtype=int)
    probe = np.array(kernel[sample_rows], copy=True).ravel()
    fraction = min(1.0, 1.5 * max(counts)/(n*n))
    while True:
        rank = max(1, int(np.ceil(fraction * len(probe))))
        provisional = -np.inf if rank == len(probe) else np.partition(probe, -rank)[-rank]
        source_parts, target_parts, value_parts = [], [], []
        for start in range(0, n, block_rows):
            block = kernel[start:start+block_rows]
            rows, cols = np.nonzero(block >= provisional)
            source_parts.append((rows + start).astype(np.int32))
            target_parts.append(cols.astype(np.int32))
            value_parts.append(block[rows, cols])
        found = sum(map(len, value_parts))
        if found >= max(counts):
            break
        if fraction == 1.0:
            raise ValueError("Fewer finite kernel entries than requested")
        fraction = min(1.0, 2*fraction)
    values = np.concatenate(value_parts)
    ordered = np.sort(values)
    cutoffs = {count: float(ordered[-count]) for count in counts}
    keep = values >= min(cutoffs.values())
    return np.concatenate(source_parts)[keep], np.concatenate(target_parts)[keep], values[keep], cutoffs


def uncovered_weights(size, rows, cols, values, cutoff, purchased):
    edges = values >= cutoff
    targets, centers = rows[edges], cols[edges]
    bought = np.zeros(size, dtype=bool)
    bought[purchased] = True
    covered = np.zeros(size, dtype=bool)
    covered[targets[bought[centers]]] = True
    counts = np.bincount(centers[~covered[targets]], minlength=size).astype(float)
    if not counts.any():
        counts.fill(1.0)
    return counts, len(targets), int((~covered).sum())
