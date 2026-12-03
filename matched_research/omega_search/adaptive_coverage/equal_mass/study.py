"""Compare target-specific and global radii in the same MaxHerding acquisition."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import native
import nearest
import support_run
from graphs import neighborhood_graphs
from native import worker
from selector import Continuation
from weight import radius_graph, target_weights


ROOT = Path(__file__).resolve().parent
METHODS = ("equal_mass_support", "global_equal_edges_support")
SCREEN = (400, 800, 1200, 1600, 2000)


def check_votes():
    neighbors = np.array([[0, 1], [1, 0], [2, 1], [3, 2]])
    choices = csr_matrix((np.ones(8), (np.repeat(np.arange(4), 2), neighbors.ravel())), shape=(4, 4))
    weights, _ = target_weights(choices.T.tocsr(), [0], [0], "uncovered_support")
    np.testing.assert_array_equal(weights, [0, 1, 2, 1])
    kernel = np.array([[1, .8, .8, .3], [.8, 1, .1, .2], [.8, .1, 1, .9], [.3, .2, .9, 1]])
    local, global_graph = neighborhood_graphs(kernel, 2)
    expected_local = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]
    np.testing.assert_array_equal(local.toarray(), expected_local)
    np.testing.assert_array_equal(global_graph.toarray(), expected_local)


def acquire():
    check_votes()
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    kernel = worker.similarity(plan)
    cache = support_run.SPARSE / "cache"
    first = np.load(cache / "first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as original:
        np.testing.assert_array_equal(first, original["local_indices"])
    with np.load(support_run.PC / "edges.npz") as archived:
        original = radius_graph(archived["edges"], len(eligible))
    k = int(np.floor(original.nnz / len(eligible) + 0.5))
    graphs = neighborhood_graphs(kernel, k)
    ids = np.arange(len(eligible))
    for t in np.linspace(0, len(eligible) - 1, 32, dtype=int):
        order = np.lexsort((ids, -np.asarray(kernel[t])))
        expected = np.sort(np.r_[t, order[order != t][:k - 1]])
        np.testing.assert_array_equal(graphs[0][t].indices, expected)
    histories, diagnostics = {}, []
    for method, graph in zip(METHODS, graphs):
        # target_weights expects center-by-target incidence. The input is voter-by-center.
        by_center = graph.T.tocsr()
        state = Continuation(cache)
        selected = first.copy()
        for budget in plan["budgets"][1:]:
            weights, _ = target_weights(by_center, selected, np.zeros(len(selected), int), "uncovered_support")
            open_voters = graph[:, selected].getnnz(axis=1) == 0
            explicit = graph[open_voters].getnnz(axis=0)
            np.testing.assert_array_equal(weights, explicit if explicit.any() else np.ones(len(eligible)))
            new, gains = state.query(weights)
            if budget == 200:
                exact, expected = worker.study.query(kernel, selected, weights)
                np.testing.assert_array_equal(new, exact)
                np.testing.assert_allclose(gains / (len(eligible) - len(selected)), expected, rtol=2e-12, atol=1e-15)
            diagnostics.append(dict(method=method, purchased=len(selected), open_voters=int(open_voters.sum()),
                                    nonzero_weights=int(np.count_nonzero(explicit)), votes=int(explicit.sum())))
            selected = np.r_[selected, new]
            if len(np.unique(selected)) != budget:
                raise ValueError("Duplicate or missing purchases")
        worker.study.save_npz(support_run.history_file("geometry", method), local=selected, rows=eligible[selected],
                              known=np.empty(0, dtype=np.int64))
        histories[method] = selected
    nearest.write(ROOT / "rounds.csv", diagnostics)
    worker.write(ROOT / "graphs.json", dict(k=k, original_links=original.nnz, links=graphs[0].nnz,
                 shared_links=graphs[0].multiply(graphs[1]).nnz, common_purchases=int(np.intersect1d(*histories.values()).size),
                 global_self_only=int((graphs[1].getnnz(axis=1) == 1).sum()),
                 eligible_sha256=worker.a.manifests.file_hash(ROOT / "inputs/eligible.npy")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "select", "nn", "screen", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = METHODS
    support_run.BLIND = set(METHODS)
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "select":
        acquire()
    elif args.stage == "nn":
        plan = worker.checked_plan(ROOT)
        for i in range(len(METHODS)):
            nearest.replay(ROOT, plan, i)
        nearest.collect(ROOT, plan)
    elif args.stage == "collect":
        support_run.collect()
    else:
        support_run.fit(args.index, SCREEN if args.stage == "screen" else None)
