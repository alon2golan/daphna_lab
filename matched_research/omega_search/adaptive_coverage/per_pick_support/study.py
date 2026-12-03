"""Refresh geometric support after each choice, keeping the common 100-label batch."""
import argparse
from pathlib import Path

import numpy as np

import native
import nearest
import support_run
from native import worker
from selector import Continuation
from weight import radius_graph


ROOT = Path(__file__).resolve().parent
FROZEN = native.PROJECTS / "cifar100_residual_support_20261203"
METHOD = "per_pick_uncovered_support"
SCREEN = (400, 800, 1200, 1600, 2000)


class OpenNeighbors:
    def __init__(self, graph, first):
        self.graph = graph
        self.open = np.ones(graph.shape[1], dtype=np.float64)
        self.open[graph[first].indices] = 0

    def weights(self):
        return self.graph @ self.open

    def cover(self, i):
        cols = self.graph.indices[self.graph.indptr[i]:self.graph.indptr[i+1]]
        self.open[cols] = 0

    def after_pick(self, i):
        self.cover(i)
        return self.weights()


def exact_first_changed_score(kernel, first, selected, weights):
    """Direct dense scan for a pick made with refreshed support."""
    coverage = np.maximum(kernel[first].max(axis=0), kernel[selected])
    scores = np.empty(len(weights), dtype=np.float64)
    for start in range(0, len(weights), 128):
        block = np.subtract(kernel[start:start+128], coverage, dtype=np.float64)
        np.maximum(block, 0, out=block)
        scores[start:start+len(block)] = (block * weights).sum(axis=1)
    scores[np.r_[first, selected]] = -np.inf
    return int(scores.argmax()), float(scores.max())


def acquire():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    cache = support_run.SPARSE / "cache"
    first = np.load(cache / "first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as stock:
        np.testing.assert_array_equal(first, stock["local_indices"])
    with np.load(support_run.PC / "edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(eligible))
    # All isolated targets have a self-edge. Every one requires a separate purchase.
    if np.count_nonzero(graph.getnnz(axis=0) == 1) <= max(plan["budgets"]):
        raise ValueError("The fixed pool should retain positive support throughout the experiment")
    with np.load(FROZEN / "geometry_uncovered_support.npz") as archived:
        original = archived["local"]
        np.testing.assert_array_equal(eligible[original], archived["rows"])
    np.testing.assert_array_equal(original[:100], first)
    dynamic = OpenNeighbors(graph, first)
    frozen = OpenNeighbors(graph, first)
    state = Continuation(cache)
    history, diagnostics = first.copy(), []
    for budget in plan["budgets"][1:]:
        previous = len(history)
        initial = frozen.weights().sum()
        for i in original[previous:budget-1]:
            frozen.cover(i)
        # Demand still open when the comparator ranks the final image in its batch.
        still_needed = frozen.weights().sum()
        frozen.cover(original[budget-1])
        chosen, gains = state.query(dynamic.weights(), decreasing_weights_after_pick=dynamic.after_pick)
        if budget == 200:
            np.testing.assert_equal(chosen[0], original[100])
            check = OpenNeighbors(graph, first)
            expected, exact_gain = exact_first_changed_score(
                worker.similarity(plan), first, int(chosen[0]), check.after_pick(int(chosen[0])))
            np.testing.assert_equal(chosen[1], expected)
            np.testing.assert_allclose(gains[1], exact_gain, rtol=1e-12, atol=1e-12)
        history = np.r_[history, chosen]
        if len(np.unique(history)) != budget:
            raise ValueError("Duplicate or missing purchases")
        diagnostics.append(dict(budget=budget, frozen_start_votes=int(initial), frozen_before_last_votes=int(still_needed),
                                shared_purchases=len(np.intersect1d(original[:budget], history))))
        print(diagnostics[-1], flush=True)
    worker.study.save_npz(support_run.history_file("geometry", METHOD), local=history,
                          rows=eligible[history], known=np.array([], dtype=np.int64))
    nearest.write(ROOT / "acquisition.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "acquire", "nn", "screen", "fit", "collect"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = (METHOD,)
    support_run.BLIND = {METHOD}
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "acquire":
        acquire()
    elif args.stage == "nn":
        plan = worker.checked_plan(ROOT)
        nearest.replay(ROOT, plan, 0)
        nearest.collect(ROOT, plan)
    elif args.stage == "collect":
        support_run.collect()
    else:
        support_run.fit(args.index, SCREEN if args.stage == "screen" else None)
