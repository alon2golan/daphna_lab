"""Ablate the probability that another candidate can replace a target's nearest label."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unit_risk"))
from replicate import make_provider, run
from weights import target_weights


def replacement_weights(method, matrix, bought, labels):
    if method not in ("replacement", "replacement_additive"):
        raise ValueError(method)
    # An eligible candidate chosen uniformly at random replaces the current
    # nearest anchor with probability count/(N-m). The denominator is common.
    coverage = np.max(matrix[bought], axis=0)
    counts = np.empty(len(coverage))
    for start in range(0, len(counts), 256):
        rows = slice(start, start + 256)
        counts[rows] = np.count_nonzero(matrix[rows] > coverage[rows, None], axis=1)
    if method == "replacement_additive":
        counts *= target_weights(matrix, bought, labels, "bootstrap")
    return counts if np.any(counts) else np.ones(len(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank", "archive", "human"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    provider = make_provider(args.bank, args.archive, args.seed, args.output.with_suffix(".json"))
    run(args.bank, args.archive, args.human, args.seed, args.output,
        methods=("replacement", "replacement_additive"), extra_weight=replacement_weights,
        synthetic_labels=provider)
