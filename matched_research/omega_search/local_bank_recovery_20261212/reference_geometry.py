"""Build original full-pool Gaussian and fixed-radius geometry on a recovered bank."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent / "graph_variance_weight_20261211/portable_full"
sys.path.insert(0, str(FULL))
import geometry
import selector


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_sparse(path, data):
    tmp = path.with_suffix(".pending.npz")
    sparse.save_npz(tmp, data, compressed=False)
    tmp.replace(path)


def top_neighbors(kernel, count):
    out = np.empty((len(kernel), count), np.int32)
    for lo in range(0, len(kernel), 48):
        block = kernel[lo:lo+48].copy()
        row = np.arange(len(block))
        block[row, lo + row] = -np.inf
        threshold = np.partition(block, -count, axis=1)[:, -count]
        for j, scores in enumerate(block):
            closer = np.flatnonzero(scores > threshold[j])
            boundary = np.flatnonzero(scores == threshold[j])[:count-len(closer)]
            chosen = np.r_[closer, boundary]
            out[lo+j] = chosen[np.lexsort((chosen, -scores[chosen]))]
    return out


def generate(name):
    data = Path("/private/tmp/local-bank-recovery-20261212") / name
    local = data / "orders"
    local.mkdir(exist_ok=True)
    geometry.DATA = data
    geometry.ORDERS = local
    features = json.loads((data / "manifest.json").read_text())
    assert sha(data / "eligible.npy") == features["splits"]["eligible"]["sha256"]
    selector.self_check()
    kernel, balls, near, changed = geometry.raw_geometry()
    save_sparse(data / "balls.npz", balls)
    print("Certified radius graph", balls.nnz, flush=True)
    pc = geometry.ball(balls, np.zeros((len(kernel), 1)), False, 1400)
    geometry.store("probcover", pc)
    raw, source_hash = geometry.canonical_max(kernel)
    geometry.store("maxherding", raw)
    covered = np.max(kernel[raw[:100]], axis=0).astype(np.float64)
    positive = selector.positive_edges(kernel, covered)
    save_sparse(data / "unit_positive_edges.npz", positive)
    print("Positive edges", positive.nnz, flush=True)
    picked = raw[:100].tolist()
    unit = np.ones(len(kernel))
    for _ in range(13):
        picked.extend(selector.gaussian_batch(positive, covered, picked, unit, 100))
    np.testing.assert_array_equal(picked, raw)
    neighbors = top_neighbors(kernel, 13)
    assert np.all(neighbors != np.arange(len(kernel))[:, None])
    for i in (0, 1234, 44000):
        row = kernel[i].copy()
        row[i] = -np.inf
        direct = np.lexsort((np.arange(len(row)), -row))[:13]
        np.testing.assert_array_equal(neighbors[i], direct)
    tmp = data / "neighbors13.pending.npy"
    np.save(tmp, neighbors)
    tmp.replace(data / "neighbors13.npy")
    records = {f: sha(data / f) for f in ("kernel.npy", "balls.npz", "unit_positive_edges.npz",
        "neighbors13.npy", "orders/maxherding.npy", "orders/probcover.npy")}
    receipt = dict(bank=name, files=records, eligible_sha256=features["splits"]["eligible"]["sha256"],
        radius=.65, raw_bandwidth=1, include_self_in_radius_graph=True, neighbor_self=False,
        near_radius_rechecked=near, radius_decisions_corrected=changed, ball_edges=balls.nnz,
        positive_edges=positive.nnz, unweighted_dense_sparse_order_replay=len(picked), source_sha256=source_hash)
    (ROOT / f"{name}_geometry.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print("All geometry verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", choices=("byol", "barlow"))
    generate(p.parse_args().bank)
