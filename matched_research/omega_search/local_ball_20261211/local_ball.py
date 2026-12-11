"""Local resolution weighting for the frozen Gaussian MaxHerding kernel."""
import heapq
import numpy as np


def _thresholds(kernel, budgets):
    n = len(kernel)
    # Mask the diagonal explicitly: duplicate images can tie at similarity one.
    ranks = n - np.minimum(n - 1, np.ceil(n / budgets).astype(int))
    result = np.empty((len(budgets), n), dtype=kernel.dtype)
    for lo in range(0, n, 64):
        block = np.array(kernel[lo:lo + 64], copy=True)
        block[np.arange(len(block)), lo + np.arange(len(block))] = -np.inf
        block.partition(np.unique(ranks), axis=1)
        result[:, lo:lo + len(block)] = block[:, ranks].T
    return result


def _batch(kernel, coverage, chosen, weights, size):
    n = len(kernel)
    bounds = np.empty(n)
    for lo in range(0, n, 64):
        gain = np.subtract(kernel[lo:lo + 64], coverage, dtype=np.float64)
        np.maximum(gain, 0, out=gain)
        bounds[lo:lo + len(gain)] = np.sum(gain * weights, axis=1)
    heap = [(-bounds[i], int(i), 0) for i in np.flatnonzero(~chosen)]
    heapq.heapify(heap)
    result = []
    for step in range(size):
        while True:
            _, i, stamp = heapq.heappop(heap)
            if stamp == step:
                break
            gain = np.maximum(np.subtract(kernel[i], coverage, dtype=np.float64), 0)
            heapq.heappush(heap, (-np.sum(gain * weights), i, step))
        np.maximum(coverage, kernel[i], out=coverage)
        chosen[i] = True
        result.append(i)
    return result


def select_order(matrix, cache_dir=None, batch_size=100, max_budget=1400):
    """Return ordered eligible-row IDs. No labels or test images are consumed."""
    n = len(matrix)
    if matrix.shape != (n, n) or n < 2 or not 0 < max_budget <= n or batch_size < 1:
        raise ValueError("Invalid kernel or acquisition budget")
    budgets = np.minimum(np.arange(batch_size, max_budget + batch_size, batch_size), max_budget)
    thresholds = _thresholds(matrix, budgets)
    coverage = np.zeros(n, dtype=np.float64)
    chosen = np.zeros(n, dtype=bool)
    order = []
    for budget, threshold in zip(budgets, thresholds):
        # Reciprocal of the local similarity deficit, bounded at kernel precision.
        weights = (coverage < threshold) / np.maximum(1.0 - threshold.astype(float), np.finfo(matrix.dtype).eps)
        if not weights.any():
            weights.fill(1)
        order.extend(_batch(matrix, coverage, chosen, weights, budget - len(order)))
        print(f"Selected {len(order)} of {max_budget}", flush=True)
    return np.asarray(order, dtype=np.int64)
