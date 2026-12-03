"""Sparse continuation of the native complete-RBF facility location objective."""
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np


def prepare(matrix, first, output, expected_hash=None):
    output.mkdir(parents=True, exist_ok=True)
    baseline = np.max(matrix[first], axis=0)
    size = len(baseline)
    indptr = np.zeros(size + 1, dtype=np.int64)
    digest = hashlib.sha256()
    if expected_hash is not None:
        with Path(matrix.filename).open('rb') as header:
            digest.update(header.read(matrix.offset))
    # Keep original float32 entries. Subtraction from the running coverage is done
    # in float64, as in the dense worker, avoiding rounded residuals in the cache.
    with (output/'columns.bin').open('wb') as columns, (output/'similarity.bin').open('wb') as values:
        for start in range(0, size, 128):
            block = np.asarray(matrix[start:start + 128])
            digest.update(memoryview(block).cast('B'))
            positive = block > baseline
            counts = positive.sum(axis=1, dtype=np.int64)
            indptr[start+1:start+1+len(block)] = indptr[start] + np.cumsum(counts)
            _, cols = np.nonzero(positive)
            cols.astype(np.int32).tofile(columns)
            block[positive].tofile(values)
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise ValueError('Native RBF checksum differs from the archived geometry')
    np.save(output/'indptr.npy', indptr)
    np.save(output/'baseline.npy', baseline)
    np.save(output/'first.npy', first)
    key = 'rbf_sha256' if expected_hash is not None else 'subset_rbf_bytes_sha256'
    (output/'cache.json').write_text(json.dumps({key:digest.hexdigest(), 'n':size, 'nnz':int(indptr[-1])}))


class Continuation:
    def __init__(self, folder):
        meta = json.loads((folder/'cache.json').read_text())
        self.indptr = np.load(folder/'indptr.npy')
        self.coverage = np.load(folder/'baseline.npy')
        self.columns = np.memmap(folder/'columns.bin', mode='r', dtype='int32')
        self.values = np.memmap(folder/'similarity.bin', mode='r', dtype='float32')
        if len(self.columns) != len(self.values) or len(self.values) != meta['nnz']:
            raise ValueError('Incomplete sparse cache')
        self.acquired = np.zeros(meta['n'], dtype=bool)
        self.acquired[np.load(folder/'first.npy')] = True

    def entries(self, i):
        lo, hi = self.indptr[i:i+2]
        return self.columns[lo:hi], self.values[lo:hi]

    def add(self, index):
        if self.acquired[index]:
            raise ValueError('Duplicate query')
        cols, values = self.entries(index)
        self.coverage[cols] = np.maximum(self.coverage[cols], values)
        self.acquired[index] = True

    def marginal_scores(self, weights):
        """Return each candidate's complete Gaussian improvement at the current purchases."""
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != self.coverage.shape or not np.isfinite(weights).all() or np.min(weights) < 0:
            raise ValueError('Invalid target weights')
        n = len(weights)
        marginal = np.zeros(n)
        for start in range(0, n, 256):
            end = min(start+256, n)
            p = self.indptr[start:end+1]
            valid = np.flatnonzero(np.diff(p))
            if not len(valid):
                continue
            cols = self.columns[p[0]:p[-1]]
            gain = np.subtract(self.values[p[0]:p[-1]], self.coverage[cols], dtype=np.float64)
            np.maximum(gain, 0, out=gain)
            gain *= weights[cols]
            marginal[start+valid] = np.add.reduceat(gain, p[valid]-p[0])
        return marginal

    def query(self, weights, batch=100, decreasing_weights_after_pick=None):
        """Select greedily. Decreasing target weights preserve every cached upper bound."""
        weights = np.asarray(weights, dtype=np.float64)
        marginal = self.marginal_scores(weights)
        heap = [(-marginal[i], int(i), 0) for i in np.flatnonzero(~self.acquired)]
        heapq.heapify(heap)
        indices, gains = [], []
        for step in range(batch):
            while True:
                bound, i, stamp = heapq.heappop(heap)
                if stamp == step:
                    break
                cols, values = self.entries(i)
                delta = np.maximum(np.subtract(values, self.coverage[cols], dtype=np.float64), 0)
                current = (delta * weights[cols]).sum(dtype=np.float64)
                heapq.heappush(heap, (-current, i, step))
            self.add(i)
            indices.append(i)
            gains.append(-bound)
            if decreasing_weights_after_pick is not None:
                updated = np.asarray(decreasing_weights_after_pick(i), dtype=np.float64)
                if (updated.shape != weights.shape or not np.isfinite(updated).all()
                        or np.any(updated < 0) or np.any(updated > weights)):
                    raise ValueError("Target weights must stay nonnegative and decrease after each pick")
                weights = updated
        return np.asarray(indices), np.asarray(gains)
