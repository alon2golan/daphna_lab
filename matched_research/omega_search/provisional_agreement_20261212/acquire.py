"""Two passes through the same selector, with just one changed target weight."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "graph_variance_weight_20261211"
if not SOURCE.is_dir():
    raise RuntimeError("The archived acquisition and audit code is required")
sys.path.insert(0, str(SOURCE))
from order import raw_inputs, load_source
from selector import gaussian_batch, positive_edges

METHODS = ("agreement_max", "agreement_pc")


def neighbors(kernel, k=13):
    n = len(kernel)
    result = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, 64):
        slab = kernel[start:start + 64].copy()
        rows = np.arange(len(slab))
        slab[rows, start + rows] = -np.inf
        threshold = np.partition(slab, n-k, axis=1)[:, n-k]
        for row, (v, cut) in enumerate(zip(slab, threshold), start):
            ids = np.r_[np.flatnonzero(v > cut), np.flatnonzero(v == cut)][:k]
            result[row] = ids
            if row % max(n//11, 1) == 0:
                truth = np.lexsort((np.arange(n), -v))[:k]
                np.testing.assert_array_equal(np.sort(ids), np.sort(truth))
    return result


def update_owners(kernel, centers, best, owner):
    for offset in range(0, len(centers), 20):
        block = np.asarray(centers[offset:offset+20], dtype=np.int64)
        similarity = kernel[block]
        target = np.arange(len(best))
        pos = similarity.argmax(axis=0)
        value = similarity[pos, target]
        improved = value > best
        best[improved] = value[improved]
        owner[improved] = block[pos[improved]]


def weights(owner, near):
    if np.any(owner < 0):
        raise ValueError("Each target needs a provisional representative")
    return (1 + np.sum(owner[near] == owner[:, None], axis=1)) / (1 + near.shape[1])


def check_small():
    x = np.array([0., .2, .5, 1., 1.18, 1.9])
    k = np.exp(-(x[:, None] - x[None, :]) ** 2)
    near = neighbors(k, 2)
    best = np.full(len(k), -np.inf)
    owner = np.full(len(k), -1, dtype=int)
    update_owners(k, [4, 1], best, owner)
    np.testing.assert_array_equal(owner, np.array([4, 1])[k[[4, 1]].argmax(axis=0)])
    assert np.allclose(best, k[[4, 1]].max(axis=0))
    for j, value in enumerate(weights(owner, near)):
        assert abs(value - np.mean(owner[np.r_[j, near[j]]] == owner[j])) < 1e-12
    tied = np.ones((3,3))
    update_owners(tied, [2, 1], np.zeros(3), owner[:3])
    np.testing.assert_array_equal(owner[:3], [2,2,2])


def trajectory(kernel, balls, near, family, ref):
    n = len(kernel)
    ones = np.ones(n)
    edges = kernel
    if family == "agreement_pc":
        pc = load_source("cifar100_probcover_all_20261202/run.py", "identical_probcover",
                         "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
        released, weighted = pc.selectors()
        pairs = np.stack(balls.nonzero())

    def batch(hist, covered, w, matrix):
        if family == "agreement_pc":
            driver = None if w is None else weighted
            return np.asarray(pc.query(released, driver, pairs, np.asarray(hist, dtype=int),
                                       ones if w is None else w), dtype=int)
        return np.asarray(gaussian_batch(matrix, covered.copy(), hist, ones if w is None else w, 100))

    # Certify the full direct parent and the omega=1 entry point at every batch.
    hist, raw_best = [], np.zeros(n)
    for pos in range(0, 1400, 100):
        picked = batch(hist, raw_best, None, edges)
        np.testing.assert_array_equal(picked, ref[pos:pos+100])
        if family == "agreement_pc":
            np.testing.assert_array_equal(batch(hist, raw_best, ones, edges), picked)
        hist.extend(picked)
        if family == "agreement_max":
            np.maximum(raw_best, kernel[picked].max(axis=0), out=raw_best)
            if pos == 0:
                edges = positive_edges(kernel, raw_best)

    hist, edges = [], kernel
    best, owner = np.zeros(n), np.full(n, -1, dtype=np.int64)
    audit = []
    for pos in range(0, 1400, 100):
        provisional = batch(hist, best, None, edges)
        if pos == 0:
            np.testing.assert_array_equal(provisional, ref[:100])
        future_best, future_owner = best.copy(), owner.copy()
        update_owners(kernel, provisional, future_best, future_owner)
        omega = weights(future_owner, near)
        assert np.min(omega) >= 1/14 and np.max(omega) <= 1
        actual = batch(hist, best, omega, edges)
        if len(actual) != 100 or len(set(hist).union(actual)) != pos+100:
            raise ValueError("A query batch contains repeated or missing images")
        audit.append(dict(budget=pos+100, proposed_overlap=int(len(np.intersect1d(actual, provisional))),
                          mean_weight=float(omega.mean()), quantiles=np.quantile(omega, [.1,.5,.9]).tolist()))
        hist.extend(actual)
        update_owners(kernel, actual, best, owner)
        if pos == 0 and family == "agreement_max":
            edges = positive_edges(kernel, best)
    return np.asarray(hist, dtype=np.int64), audit


def run(bank):
    check_small()
    kernel, graph, eligible, max_ref, pc_ref, meta = raw_inputs(bank)
    folder = ROOT / bank / "orders"
    folder.mkdir(parents=True, exist_ok=True)
    near = neighbors(kernel)
    meta["training_neighborhood_sha256"] = hashlib.sha256(near.astype("<i4").tobytes()).hexdigest()
    meta["arms"] = {}
    for name, ref in zip(METHODS, (max_ref, pc_ref)):
        picked, trace = trajectory(kernel, graph, near, name, ref)
        dest = folder / (name + ".npz")
        tmp = dest.with_suffix(".pending.npz")
        with tmp.open("wb") as stream:
            np.savez(stream, local=picked, rows=eligible[picked])
        tmp.replace(dest)
        meta["arms"][name] = dict(unit_replay=1400, trace=trace,
            order_sha256=hashlib.sha256(eligible[picked].astype("<i8").tobytes()).hexdigest())
        (folder.parent / "order_audit.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(bank, name, "complete", trace[0], trace[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=["byol", "simclr", "imagenet50"])
    run(parser.parse_args().bank)
