"""Factor the target weight in the first and later MaxHerding batches."""
import argparse
from pathlib import Path

import numpy as np

import native
import nearest
import support_run
from native import worker
from selector import Continuation, prepare as build_cache
from weight import radius_graph, target_weights


ROOT = Path(__file__).resolve().parent
METHODS = ("initial_density_then_unit", "uncovered_support_from_empty")
SCREEN = (400, 800, 1200, 1600, 2000)


def graph_for_pool(size):
    with np.load(support_run.PC / "edges.npz") as archive:
        return radius_graph(archive["edges"], size)


def initialize():
    plan = worker.checked_plan(ROOT)
    kernel = worker.similarity(plan)
    n = len(kernel)
    graph = graph_for_pool(n)
    empty = np.empty(0, dtype=np.int64)
    degrees = np.asarray(graph.getnnz(axis=1), dtype=float)
    calculated, _ = target_weights(graph, empty, empty, "uncovered_support")
    np.testing.assert_array_equal(degrees, calculated)
    unit, _ = worker.study.query(kernel, empty, np.ones(n))
    with np.load(native.STOCK / "uniform/after_0000.npz") as stock:
        np.testing.assert_array_equal(unit, stock["local_indices"])
    first, _ = worker.study.query(kernel, empty, degrees)
    if len(first) != 100 or len(np.unique(first)) != 100:
        raise ValueError("Invalid first 100")
    cache = ROOT / "cache"
    sha = worker.source.read(Path(plan["geometry"]) / "geometry.json")["files"]["rbf"]["sha256"]
    if not (cache / "cache.json").is_file():
        build_cache(kernel, first, cache, expected_hash=sha)
    np.testing.assert_array_equal(first, np.load(cache / "first.npy"))
    if worker.source.read(cache / "cache.json")["rbf_sha256"] != sha:
        raise ValueError("Unmatched Gaussian matrix for weighted first batch")
    # The new checkout's prior warm-start entry is a symlink into the archive.
    # Replace the local directory entry atomically, preserving the archive itself.
    warm = ROOT / "uniform/after_0000.npz"
    temporary = warm.with_name("new_first.npz")
    worker.study.save_npz(temporary, local_indices=first)
    temporary.replace(warm)
    worker.write(ROOT / "first_identity.json", dict(
        warm_sha256=worker.a.manifests.file_hash(warm), n=len(first),
        overlap_with_original=len(np.intersect1d(first, unit))))


def select(index):
    plan = worker.checked_plan(ROOT)
    order = np.load(ROOT / "inputs/eligible.npy")
    bought = np.load(ROOT / "cache/first.npy")
    warm = ROOT / "uniform/after_0000.npz"
    if worker.source.read(ROOT/"first_identity.json")["warm_sha256"] != worker.a.manifests.file_hash(warm):
        raise ValueError("First batch changed")
    with np.load(warm) as actual:
        np.testing.assert_array_equal(actual["local_indices"], bought)
    graph = graph_for_pool(len(order))
    state = Continuation(ROOT / "cache")
    method = METHODS[index]
    for budget in plan["budgets"][1:]:
        weights = np.ones(len(order))
        if method == "uncovered_support_from_empty":
            weights, _ = target_weights(graph, bought, np.zeros(len(bought), dtype=int), "uncovered_support")
        new, gains = state.query(weights)
        if budget == 200:
            exact, expected = worker.study.query(worker.similarity(plan), bought, weights)
            np.testing.assert_array_equal(new, exact)
            np.testing.assert_allclose(gains/(len(order)-len(bought)), expected, rtol=2e-12, atol=1e-15)
        bought = np.r_[bought, new]
        if len(np.unique(bought)) != budget:
            raise ValueError("Duplicate or missing purchases")
    path = support_run.history_file("geometry", method)
    worker.study.save_npz(path, local=bought, rows=order[bought], known=np.array([], dtype=int))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare","initialize","select","nn","screen","fit","collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = METHODS
    support_run.BLIND = set(METHODS)
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "initialize":
        initialize()
    elif args.stage == "select":
        select(args.index)
    elif args.stage == "nn":
        # Both new methods share the newly computed and fingerprinted first batch.
        nearest.STOCK = ROOT
        plan = worker.checked_plan(ROOT)
        for idx in range(len(METHODS)):
            nearest.replay(ROOT, plan, idx)
        nearest.collect(ROOT, plan)
    else:
        support_run.SPARSE = ROOT
        if args.stage == "collect":
            support_run.collect()
        else:
            support_run.fit(args.index, SCREEN if args.stage == "screen" else None)
