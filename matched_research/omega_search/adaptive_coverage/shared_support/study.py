"""Run the original hard-support experiment with degree-normalized target contributions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import native
import nearest
import support_run
from weight import target_weights


ROOT = Path(__file__).resolve().parent
METHOD = "shared_uncovered_support"
SCREEN = (400, 800, 1200, 1600, 2000)


def check_weights():
    graph = np.eye(5, dtype=np.int8)
    graph[1:4, 1:4] = 1
    graph = csr_matrix(graph)
    observed = np.array([0])
    original, _ = target_weights(graph, [0], observed, "uncovered_support")
    shared, stats = target_weights(graph, [0], observed, METHOD)
    np.testing.assert_array_equal(original, [0, 3, 3, 3, 1])
    np.testing.assert_allclose(shared, [0, 1, 1, 1, 1])
    assert stats["uncovered"] == 4
    fallback, _ = target_weights(graph, np.arange(5), np.zeros(5), METHOD)
    np.testing.assert_array_equal(fallback, np.ones(5))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "acquire", "nn", "screen", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = (METHOD,)
    support_run.BLIND = {METHOD}
    support_run.ACQUISITIONS = [("geometry", METHOD)]
    if args.stage == "prepare":
        check_weights()
        support_run.prepare()
    elif args.stage == "acquire":
        support_run.acquire(0)
    elif args.stage == "nn":
        plan = native.worker.checked_plan(ROOT)
        nearest.replay(ROOT, plan, 0)
        nearest.collect(ROOT, plan)
    elif args.stage == "collect":
        support_run.collect()
    else:
        support_run.fit(args.index, SCREEN if args.stage == "screen" else None)
