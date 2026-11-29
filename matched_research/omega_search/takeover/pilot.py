"""Normalize a target's coverage gain by its mean gain when its nearest label changes."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gain"))
from pilot_gain import run, target_weights


def weights(method, similarity, acquired, observed):
    if method not in ("takeover", "takeover_uniform"):
        raise ValueError(method)
    # The native matrix is symmetric. Row j contains all candidates for target j.
    coverage = np.max(similarity[acquired], axis=0)
    risk = np.ones(len(coverage))
    if method == "takeover":
        risk = target_weights(similarity, acquired, observed, "bootstrap") - 1
    omega = np.zeros(len(coverage))
    for start in range(0, len(coverage), 128):
        sl = slice(start, start + 128)
        gains = np.maximum(0, similarity[sl] - coverage[sl, None])
        count = np.count_nonzero(gains, axis=1)
        total = np.sum(gains, axis=1, dtype=np.float64)
        np.divide(risk[sl] * count, total, out=omega[sl], where=total > 0)
    return omega if omega.any() else np.ones(len(coverage))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        p.add_argument(name, type=Path)
    p.add_argument("seed", type=int, choices=(20261129, 20261130, 20261201))
    args = p.parse_args()
    run(args.bank, args.archive, args.human, args.seed, HERE / f"pilot_{args.seed}.csv",
        methods=("takeover", "takeover_uniform"), extra_weight=weights)
