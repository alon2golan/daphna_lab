"""Use an expected one purchase per neighborhood to choose its radius."""
import argparse
from pathlib import Path

import numpy as np

import native
import nearest
import support_run
from native import worker
from neighborhood import edge_counts, strongest_edges, uncovered_weights
from selector import Continuation


ROOT = Path(__file__).resolve().parent
METHODS = ("budget_radius_support", "fixed_mean_radius_support")
SCREEN = (400, 800, 1200, 1600, 2000)


def direct_check(kernel, cutoff, selected, weights):
    open_targets = np.ones(len(kernel), dtype=bool)
    for first in range(0, len(kernel), 128):
        block = kernel[first:first+128]
        open_targets[first:first+len(block)] = ~(block[:, selected] >= cutoff).any(axis=1)
    expected = np.zeros(len(kernel), dtype=int)
    for rows in np.array_split(np.flatnonzero(open_targets), 200):
        if len(rows):
            expected += (kernel[rows] >= cutoff).sum(axis=0)
    np.testing.assert_array_equal(weights, expected if expected.any() else np.ones(len(kernel)))


def acquire():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT/"inputs/eligible.npy")
    cache = support_run.SPARSE/"cache"
    first = np.load(cache/"first.npy")
    with np.load(native.STOCK/"uniform/after_0000.npz") as original:
        np.testing.assert_array_equal(first, original["local_indices"])
    kernel = worker.similarity(plan)
    if kernel.shape != (len(eligible), len(eligible)) or plan["budgets"] != list(range(100, 2001, 100)):
        raise ValueError("Unexpected kernel or acquisition schedule")
    counts = edge_counts(len(eligible), plan["budgets"][:-1])
    constant = int(np.floor(np.mean(list(counts.values())) + 0.5))
    rows, cols, values, cutoffs = strongest_edges(kernel, set(counts.values()) | {constant})
    diagnostics = []
    for method in METHODS:
        state, selected = Continuation(cache), first.copy()
        for budget in plan["budgets"][1:]:
            m = len(selected)
            count = counts[m] if method == METHODS[0] else constant
            cutoff = cutoffs[count]
            weights, edges, remaining = uncovered_weights(len(eligible), rows, cols, values, cutoff, selected)
            tied = (values == cutoff).sum()
            if not edges-tied < count <= edges:
                raise ValueError("Inexact full-pool order statistic")
            if m == 100:
                direct_check(kernel, cutoff, selected, weights)
                exact, gains = worker.study.query(kernel, selected, weights)
            new, actual = state.query(weights)
            if m == 100:
                np.testing.assert_array_equal(new, exact)
                np.testing.assert_allclose(actual/(len(eligible)-m), gains, rtol=2e-12, atol=1e-15)
            selected = np.r_[selected, new]
            if len(np.unique(selected)) != budget:
                raise ValueError("Duplicate or missing purchases")
            diagnostics.append(dict(method=method, purchased=m, target_edges=count, actual_edges=edges,
                                    cutoff=cutoff, mean_neighbors=edges/len(eligible), open_images=remaining))
        worker.study.save_npz(support_run.history_file("geometry", method), local=selected, rows=eligible[selected],
                              known=np.empty(0, dtype=np.int64))
    nearest.write(ROOT/"scales.csv", diagnostics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "acquire", "nn", "screen", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = METHODS
    support_run.BLIND = set(METHODS)
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "acquire":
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
