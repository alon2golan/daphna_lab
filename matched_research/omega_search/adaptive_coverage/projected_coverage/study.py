"""Use the published selectors' paired archive and original neural evaluator."""
import argparse
from pathlib import Path

import numpy as np

import native
import support_run
from native import worker
from nearest import collect, replay
from projection import target_weights
from selector import Continuation
from weight import radius_graph


ROOT = Path(__file__).resolve().parent
METHOD = "projected_radius_gain"
SCREEN = (400, 800, 1200, 1600, 2000)


def acquire():
    plan = worker.checked_plan(ROOT)
    order = np.load(ROOT / "inputs/eligible.npy")
    matrix = worker.similarity(plan)
    state = Continuation(support_run.SPARSE / "cache")
    bought = np.load(support_run.SPARSE / "cache/first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as archive:
        np.testing.assert_array_equal(archive["local_indices"], bought)
    with np.load(support_run.PC / "edges.npz") as archive:
        graph = radius_graph(archive["edges"], len(order))
    edges = graph.tocoo()
    edge_values = matrix[edges.row, edges.col]
    diagnostics = []
    for budget in plan["budgets"][1:]:
        open_targets = graph[bought].getnnz(axis=0) == 0
        weights = target_weights(state.coverage, open_targets, state.columns, state.values,
                                 edges.col, edge_values)
        chosen, gains = state.query(weights)
        if budget == 200:
            exact, expected = worker.study.query(matrix, bought, weights)
            np.testing.assert_array_equal(chosen, exact)
            np.testing.assert_allclose(gains / (len(order) - len(bought)), expected,
                                       rtol=2e-12, atol=1e-15)
        hard_scores = np.asarray(graph @ open_targets.astype(np.int64)).ravel()
        diagnostics.append(dict(budget=budget, open_targets=int(open_targets.sum()),
                                actual_new=int(hard_scores[chosen[0]]), best_new=int(hard_scores.max())))
        bought = np.r_[bought, chosen]
        if len(np.unique(bought)) != budget:
            raise ValueError("Duplicate or missing purchases")
    path = support_run.history_file("geometry", METHOD)
    worker.study.save_npz(path, local=bought, rows=order[bought], known=np.array([], dtype=int))
    worker.write(path.with_suffix(".json"), diagnostics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "acquire", "nn", "screen", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = (METHOD,)
    support_run.BLIND = {METHOD}
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "acquire":
        acquire()
    elif args.stage == "nn":
        plan = worker.checked_plan(ROOT)
        replay(ROOT, plan, 0)
        collect(ROOT, plan)
    elif args.stage in ("screen", "fit"):
        support_run.fit(args.index, SCREEN if args.stage == "screen" else None)
    else:
        support_run.collect()
