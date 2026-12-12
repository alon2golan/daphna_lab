"""Batch-frozen angular surrogate error in the original coverage selectors."""
import argparse
import ast
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "relative_density_weight_20261212"
sys.path.insert(0, str(PRIOR))
from orders import BUDGETS, DATA, FULL, PREVIOUS, STL, STL_DATA, sha, unit


def normalized(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return np.ascontiguousarray(x / norms)


def input_bank(bank):
    if bank == "cifar":
        sys.path.insert(0, str(FULL))
        import geometry
        expected = json.loads((FULL / "manifest.json").read_text())
        assert sha(DATA / "eligible.npy") == expected["files"]["eligible"]
        x = np.load(DATA / "eligible.npy")
        raw = normalized(x)
        k, balls, _, _ = geometry.raw_geometry()
        phi = np.load(DATA / "phi.npy")
        assert phi.shape == (45000, 100)
        np.testing.assert_allclose(phi.T @ phi, np.eye(100) * 450., atol=1e-7, rtol=0)
        audit = json.loads((FULL / "geometry.json").read_text())
        assert balls.nnz == audit["radius_edges"]
        spectral_info = dict(eigen=audit["eigen"], file_sha256=sha(DATA / "phi.npy"))
        refdir = DATA / "orders"
        positive = DATA / "unit_positive_edges.npz"
        from scipy import sparse
        def maximum(weight_for):
            coverage = np.zeros(len(k))
            first = geometry.g.gaussian_batch(k, coverage, [], weight_for([]), 100)
            parent = np.load(refdir / "maxherding.npy")
            np.testing.assert_array_equal(first, parent[:100])
            # This positive-edge map was computed on precisely the verified unit first 100.
            edges = sparse.load_npz(positive).tocsr()
            for row in [0, 199, 2000, 13000, 44999]:
                np.testing.assert_array_equal(edges[row].indices, np.flatnonzero(k[row] > coverage))
                np.testing.assert_array_equal(edges[row].data, k[row, edges[row].indices])
            hist = first
            for b in BUDGETS[1:]:
                hist.extend(geometry.g.gaussian_batch(edges, coverage, hist, weight_for(hist), 100))
            return np.array(hist)
        return raw, normalized(phi), k, np.array(balls.nonzero()), maximum, refdir, spectral_info
    sys.path.insert(0, str(STL))
    import run as stl
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    path = STL_DATA / "inputs/train_features.npy"
    assert sha(path) == json.loads((STL / "bank_audit.json").read_text())["feature_hashes"]["train_features"]
    raw = unit(np.load(path))
    zz = torch.from_numpy(np.ascontiguousarray(raw))
    rbf, _, modified = stl.published_max()
    kk = rbf.compute_kernel(zz, zz, 1., batch_size=1024).contiguous()
    k = kk.numpy()
    coords, eigen = stl.coordinates(stl.normalized_graph(k), 10)
    original = json.loads((STL / "orders.json").read_text())["eigenspace"]
    for field in ("leading", "last", "next_value"):
        np.testing.assert_allclose(eigen[field], original[field], rtol=0, atol=1e-10)
    def maximum(weight_for):
        hist = np.empty(0, int)
        for _ in BUDGETS:
            hist = np.r_[hist, stl.max_batch(modified, rbf, zz, kk, hist, weight_for(hist))]
        return hist
    edges = np.asarray(np.nonzero(torch.cdist(zz, zz).numpy() < .65))
    return raw, normalized(coords), k, edges, maximum, STL_DATA / "orders", dict(eigen=eigen)


def probcover_selector(edges):
    sys.path.insert(0, str(PREVIOUS / "local_simclr"))
    from select_local import release_query
    original, weighted = release_query()
    adapter = HERE.parent / "probcover_all/run.py"
    assert sha(adapter) == "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17"
    source = adapter.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "query")
    scope = dict(np=np, pd=pd, SimpleNamespace=SimpleNamespace, os=os, redirect_stdout=redirect_stdout)
    exec(compile(ast.get_source_segment(source, node), str(adapter), "exec"), scope)
    parent = SimpleNamespace(select_samples=original)
    def choose(weight_for):
        history = np.empty(0, int)
        for _ in BUDGETS:
            addition = scope["query"](parent, weighted, edges, history, weight_for(history))
            history = np.r_[history, addition]
        return history
    return choose


class AngularWeight:
    def __init__(self, kernel, directions):
        self.kernel = kernel
        self.directions = normalized(directions.astype(np.float64, copy=False))
        self.best = np.full(len(kernel), -np.inf)
        self.anchor = np.full(len(kernel), len(kernel), dtype=int)
        self.seen = 0
        self.rounds = {}
        self.first = None

    def __call__(self, history):
        if not len(history):
            return np.ones(len(self.kernel))
        assert len(history) == self.seen + 100
        for i in history[self.seen:]:
            similarity = self.kernel[i]
            replace = (similarity > self.best) | ((similarity == self.best) & (i < self.anchor))
            self.best[replace] = similarity[replace]
            self.anchor[replace] = i
        self.seen = len(history)
        # Do not allocate an additional entire candidate-by-feature bank.
        cosine = np.empty(len(self.anchor))
        for start in range(0, len(cosine), 1024):
            sl = slice(start, start + 1024)
            cosine[sl] = np.einsum("ij,ij->i", self.directions[sl], self.directions[self.anchor[sl]])
        error = np.arccos(np.clip(cosine, -1, 1)) / np.pi
        error[self.anchor == np.arange(len(error))] = 0.
        if self.seen == 100:
            self.first = (self.anchor.copy(), error.copy())
            sample = np.linspace(0, len(self.kernel)-1, 177).astype(int)
            centers = np.sort(history)
            np.testing.assert_array_equal(self.anchor[sample], centers[self.kernel[centers][:, sample].argmax(axis=0)])
        assert np.all((error >= 0) & (error <= 1))
        self.rounds[self.seen] = dict(mean=float(error.mean()),
            quantiles=np.quantile(error, [0, .1, .5, .9, 1]).tolist())
        return .5 + error


def main(bank):
    output = HERE / bank
    output.mkdir(exist_ok=True)
    raw, graph, kernel, edges, max_selector, refs, coords_info = input_bank(bank)
    n = len(raw)
    audit = dict(bank=bank, eligible=n, classes=graph.shape[1], graph=coords_info, parents={}, arms={})
    for parent, sel in (("probcover", probcover_selector(edges)), ("maxherding", max_selector)):
        path = refs / (parent + ".npy")
        expected = np.load(path)
        replay = sel(lambda s: np.ones(n))
        np.testing.assert_array_equal(replay, expected)
        audit["parents"][parent] = dict(unit_replay=len(replay), reference_sha256=sha(path))
        print(bank, parent, "matched all 1400 original selections", flush=True)
        for space, directions in [("graph", graph), ("raw", raw)]:
            arm = space + "_" + parent
            target = AngularWeight(kernel, directions)
            chosen = sel(target)
            np.testing.assert_array_equal(chosen[:100], expected[:100])
            assert len(chosen) == len(np.unique(chosen)) == 1400
            dest = output / (arm + ".npy")
            np.save(dest, np.asarray(chosen, dtype=np.int64))
            np.savez_compressed(output / (arm + "_first100.npz"), anchor=target.first[0].astype(np.int32),
                                error=target.first[1].astype(np.float32))
            audit["arms"][arm] = dict(order_sha256=sha(dest), first_100_equal=100,
                overlap={int(b):len(set(chosen[:b]) & set(expected[:b])) for b in BUDGETS},
                error_by_starting_budget=target.rounds)
            temporary = output / "geometry.pending"
            temporary.write_text(json.dumps(audit, indent=2) + "\n")
            temporary.replace(output / "geometry.json")
            print(bank, arm, "finished; overlap", audit["arms"][arm]["overlap"][1400], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("bank", choices=["stl", "cifar"])
    main(cli.parse_args().bank)
