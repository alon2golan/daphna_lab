"""Weight covered targets by the marginal utility of observing their predicted class."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gain"))
from pilot_gain import run


def weight(method, similarity, acquired, observations):
    if method != "class_utility":
        raise ValueError(method)
    nearest = similarity[acquired].argmax(axis=0)
    counts = np.bincount(observations, minlength=100)
    predicted = observations[nearest]
    return np.log1p(1 / (1 + counts[predicted]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        p.add_argument(name, type=Path)
    p.add_argument("seed", type=int, choices=(20261129, 20261130, 20261201))
    args = p.parse_args()
    run(args.bank, args.archive, args.human, args.seed, HERE / f"pilot_{args.seed}.csv",
        methods=("class_utility",), extra_weight=weight)
