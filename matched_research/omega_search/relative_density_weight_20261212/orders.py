"""Replace the unit target contribution by reciprocal local outlier factor."""
import argparse
import ast
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "graph_variance_weight_20261211"
FULL = PREVIOUS / "portable_full"
STL = PREVIOUS / "portable_stl"
DATA = Path("/private/tmp/gv-full-simclr-20261211")
STL_DATA = Path("/private/tmp/graph-weight-stl10")
BUDGETS = tuple(range(100, 1401, 100))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit(values):
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def target_weights(z, similarity, k=13):
    n = len(z)
    ids = np.empty((n, k), np.int64)
    distances = np.empty((n, k), np.float64)
    z64 = z.astype(np.float64)
    near_ties = 0
    for start in range(0, n, 64):
        block = similarity[start:start + 64].copy()
        ix = np.arange(len(block))
        block[ix, start + ix] = -np.inf
        thresholds = np.partition(block, n-k, axis=1)[:, n-k]
        for row, (scores, threshold) in enumerate(zip(block, thresholds), start):
            # The archived float32 monotone kernel screens candidates. Compute all
            # final distances from actual unit features in float64, resolving ties.
            pool = np.flatnonzero(scores >= threshold - 5e-6)
            d = np.linalg.norm(z64[pool] - z64[row], axis=1)
            by_distance = np.lexsort((pool, d))
            if len(pool) > k:
                near_ties += int(d[by_distance[k]] == d[by_distance[k-1]])
            ids[row] = pool[by_distance[:k]]
            distances[row] = d[by_distance[:k]]
            if row % max(1, n//23) == 0:
                all_d = np.linalg.norm(z64 - z64[row], axis=1)
                all_d[row] = np.inf
                np.testing.assert_array_equal(ids[row], np.lexsort((np.arange(n), all_d))[:k])
    radius = distances[:, -1]
    denom = np.maximum(distances, radius[ids]).mean(axis=1)
    density = 1 / np.maximum(denom, np.finfo(np.float64).eps)
    weight = density / density[ids].mean(axis=1)
    if not (np.isfinite(weight).all() and np.all(weight > 0)):
        raise ValueError("Invalid relative-density weights")
    return weight, {"cutoff_ties": near_ties, "zero_reachability": int((denom == 0).sum()),
                    "mean": float(weight.mean()), "std": float(weight.std()),
                    "percentiles": dict(zip(("0", "1", "10", "50", "90", "99", "100"),
                                            np.percentile(weight, [0, 1, 10, 50, 90, 99, 100]).tolist()))}


def ball_trajectory(edges, weight):
    # Use the same paired release and index-order adapter as the archived arms.
    sys.path.insert(0, str(PREVIOUS / "local_simclr"))
    from select_local import release_query
    original, modified = release_query()
    support = ROOT.parent / "probcover_all/run.py"
    if sha(support) != "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17":
        raise ValueError("ProbCover adapter changed")
    source = support.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "query")
    ns = dict(np=np, pd=pd, SimpleNamespace=SimpleNamespace, os=os, redirect_stdout=redirect_stdout)
    exec(compile(ast.get_source_segment(source, node), str(support), "exec"), ns)
    obj = SimpleNamespace(select_samples=original)
    picked = np.empty(0, int)
    for _ in BUDGETS:
        batch = ns["query"](obj, modified, edges, picked, weight)
        picked = np.r_[picked, batch]
    return picked


def checked_order(out, method, reference, replay, weighted, weights):
    ref = np.load(reference)
    np.testing.assert_array_equal(replay, ref)
    if len(weighted) != 1400 or len(np.unique(weighted)) != 1400:
        raise ValueError("Incomplete weighted acquisition")
    dest = out / (method + ".npy")
    np.save(dest, weighted.astype(np.int64))
    return {"reference_sha256": sha(reference), "unit_replay": len(ref),
            "candidate_sha256": sha(dest),
            "overlap": {str(b): int(len(np.intersect1d(ref[:b], weighted[:b]))) for b in BUDGETS},
            "mean_target_weight_of_selected": {str(b): float(weights[weighted[:b]].mean()) for b in BUDGETS},
            "mean_target_weight_of_baseline": {str(b): float(weights[ref[:b]].mean()) for b in BUDGETS}}


def run(bank):
    out = ROOT / bank
    out.mkdir(exist_ok=True)
    if bank == "cifar":
        sys.path.insert(0, str(FULL))
        import geometry
        x = np.load(DATA / "eligible.npy")
        if sha(DATA / "eligible.npy") != json.loads((FULL / "manifest.json").read_text())["files"]["eligible"]:
            raise ValueError("Changed CIFAR features")
        if not (DATA / "kernel.npy").is_file():
            raise FileNotFoundError("Expected archived full-pool kernel")
        kernel, balls, _, _ = geometry.raw_geometry()
        edges = np.asarray(balls.nonzero())
        def gaussian(w):
            return geometry.g.greedy_trajectory(kernel, lambda history: w, 1400)
        inputs = DATA
    else:
        sys.path.insert(0, str(STL))
        import run as stl
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if sha(STL_DATA / "inputs/train_features.npy") != json.loads((STL / "bank_audit.json").read_text())["feature_hashes"]["train_features"]:
            raise ValueError("Changed STL features")
        x = np.load(STL_DATA / "inputs/train_features.npy")
        zz = torch.from_numpy(np.ascontiguousarray(unit(x)))
        rbf, _, modified = stl.published_max()
        kk = rbf.compute_kernel(zz, zz, 1., batch_size=1024).contiguous()
        kernel = kk.numpy()
        edges = np.asarray(np.nonzero(torch.cdist(zz, zz).numpy() < .65))
        def gaussian(w):
            picked = np.empty(0, int)
            for _ in BUDGETS:
                picked = np.r_[picked, stl.max_batch(modified, rbf, zz, kk, picked, w)]
            return picked
        inputs = STL_DATA
    weights, audit = target_weights(unit(x), kernel)
    np.save(out / "weights.npy", weights)
    audit.update(bank=bank, neighbors=13, eligible=len(weights), weights_sha256=sha(out / "weights.npy"))
    print(bank, "weights", audit, flush=True)
    ones = np.ones(len(x))
    for method, selector in (("probcover", lambda w: ball_trajectory(edges, w)), ("maxherding", gaussian)):
        parent = inputs / "orders" / (method + ".npy")
        replay = selector(ones)
        np.testing.assert_array_equal(replay, np.load(parent))
        result = selector(weights)
        audit[method] = checked_order(out, method, parent, replay, result, weights)
        (out / "geometry.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(bank, method, "1400 selections verified; overlap", audit[method]["overlap"]["1400"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("bank", choices=["cifar", "stl"])
    run(cli.parse_args().bank)
