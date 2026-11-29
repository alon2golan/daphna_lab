"""Package the predeclared CIFAR-100 low-budget grid for the dashboard."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from low_score import BUDGETS
from score import npc


def package(readouts, comparator, output):
    keys = ["condition", "seed", "budget"]
    expected = pd.MultiIndex.from_product(
        [npc.CONDITIONS, (80, 81, 82), BUDGETS], names=keys
    )
    main = pd.read_csv(readouts).set_index(keys)
    extra = pd.read_csv(comparator).set_index(keys)
    if any(
        not frame.index.is_unique or set(frame.index) != set(expected)
        for frame in (main, extra)
    ):
        raise ValueError("Both low-budget grids must contain all 84 seed pairs")
    scores = main.filter(regex="_pct$").join(extra[["pt_ncm_pct"]]).reindex(expected)
    if (
        not np.isfinite(scores).all().all()
        or ((scores < 0) | (scores > 100)).any().any()
    ):
        raise ValueError("Invalid test accuracy")
    scores.round(4).to_csv(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("readouts", "comparator", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    package(args.readouts, args.comparator, args.output)
