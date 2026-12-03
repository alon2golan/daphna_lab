"""Average the existing hard-support target weight over all Gaussian similarity cutoffs."""
import argparse
from pathlib import Path

import numpy as np

import native
import nearest
import support_run
from native import worker
from selector import Continuation


ROOT = Path(__file__).resolve().parent
METHOD = "integrated_uncovered_support"
SCREEN = (400, 800, 1200, 1600, 2000)


def acquire():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    cache = support_run.SPARSE / "cache"
    geometry = worker.source.read(Path(plan["geometry"]) / "geometry.json")
    if worker.source.read(cache / "cache.json")["rbf_sha256"] != geometry["files"]["rbf"]["sha256"]:
        raise ValueError("Gaussian cache differs from the native matrix")
    state = Continuation(cache)
    selected = np.load(cache / "first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as first:
        np.testing.assert_array_equal(selected, first["local_indices"])
    unit = np.ones(len(eligible))
    for budget in plan["budgets"][1:]:
        omega = state.marginal_scores(unit)
        if np.count_nonzero(omega[state.acquired]):
            raise ValueError("Purchased centers should have zero remaining gain")
        if not np.any(omega):
            omega = unit
        if budget == 200:
            kernel = worker.similarity(plan)
            best = kernel[selected].max(axis=0)
            for rows in np.array_split(np.arange(len(eligible)), 180):
                direct = np.maximum(np.subtract(kernel[rows], best, dtype=np.float64), 0).sum(axis=1)
                np.testing.assert_allclose(direct, omega[rows], rtol=1e-12, atol=1e-13)
            exact, expected = worker.study.query(kernel, selected, omega)
        picked, gains = state.query(omega)
        if budget == 200:
            np.testing.assert_array_equal(picked, exact)
            np.testing.assert_allclose(gains/(len(eligible)-len(selected)), expected, rtol=2e-12, atol=1e-15)
        selected = np.r_[selected, picked]
        if len(np.unique(selected)) != budget:
            raise ValueError("Repeated or missing purchases")
        print(budget, "purchases", np.count_nonzero(omega), "positive target weights", flush=True)
    worker.study.save_npz(support_run.history_file("geometry", METHOD), local=selected, rows=eligible[selected],
                          known=np.array([], dtype=np.int64))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "acquire", "nn", "screen", "fit", "collect"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = (METHOD,)
    support_run.BLIND = {METHOD}
    if args.stage == "prepare":
        native.prepare()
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
