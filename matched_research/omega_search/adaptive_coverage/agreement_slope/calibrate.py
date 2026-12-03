"""Change only the target weight in the original 45k Gaussian MaxHerding study."""
import argparse
from pathlib import Path

import numpy as np

import native
import support_run
from native import worker
from selector import Continuation
from trend import fit, nearest_purchased_pairs, scale, weights


ROOT = Path(__file__).resolve().parent
FIXED = "rising_coverage_slope"
LEARNED = "observed_agreement_slope"
SCREEN = (400, 800, 1200, 1600, 2000)
HISTORIES = [("geometry", FIXED), *((condition, LEARNED) for condition in native.CONDITIONS)]


def acquire(index):
    condition, method = HISTORIES[index]
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    kernel = worker.similarity(plan)
    cache = support_run.SPARSE / "cache"
    state = Continuation(cache)
    bought = np.load(cache / "first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as reference:
        np.testing.assert_array_equal(bought, reference["local_indices"])
    observed = np.empty(0, dtype=int)
    if method == LEARNED:
        noise = plan["noises"][condition]
        oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
        observed = oracle.query(eligible[bought])
    logs = []
    for budget in plan["budgets"][1:]:
        pair_similarity, neighbor = nearest_purchased_pairs(kernel[np.ix_(bought, bought)])
        low, high = float(pair_similarity.min()), float(pair_similarity.max())
        coordinate = scale(state.coverage.astype(float), low, high)
        slopes = np.array([0., 1.])
        log = dict(budget=budget, low=low, high=high)
        if method == LEARNED:
            correct = observed == observed[neighbor]
            intercept, slopes = fit(scale(pair_similarity, low, high), correct)
            log.update(intercept=intercept, bought_agreement=float(correct.mean()))
        log.update(left=float(slopes[0]), right=float(slopes[1]))
        omega = weights(coordinate, slopes)
        chosen, gains = state.query(omega)
        if budget == 200:
            dense, expected = worker.study.query(kernel, bought, omega)
            np.testing.assert_array_equal(chosen, dense)
            np.testing.assert_allclose(gains/(len(omega)-len(bought)), expected, rtol=2e-12, atol=1e-15)
        if method == LEARNED:
            new = oracle.query(eligible[chosen])
            best = kernel[np.ix_(bought, chosen)].argmax(axis=0)
            actual = (new == observed[best]).astype(float)
            x = coordinate[chosen]
            predicted = np.clip(intercept + slopes[0]*(x-0.5*x*x) + slopes[1]*0.5*x*x, 0, 1)
            log.update(new_agreement=float(actual.mean()), new_brier=float(((actual-predicted)**2).mean()),
                       constant_brier=float(((actual-correct.mean())**2).mean()))
            observed = np.r_[observed, new]
        bought = np.r_[bought, chosen]
        if len(np.unique(bought)) != budget:
            raise ValueError("Duplicate or missing acquisition")
        logs.append(log)
        print(condition, method, log, flush=True)
    path = support_run.history_file(condition, method)
    worker.study.save_npz(path, local=bought, rows=eligible[bought], known=observed)
    worker.write(path.with_suffix(".json"), logs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "acquire", "screen", "fit", "collect"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = (FIXED, LEARNED)
    support_run.BLIND = {FIXED}
    if args.action == "prepare":
        support_run.prepare()
    elif args.action == "acquire":
        acquire(args.index)
    elif args.action in ("screen", "fit"):
        support_run.fit(args.index, SCREEN if args.action == "screen" else None)
    else:
        support_run.collect()
