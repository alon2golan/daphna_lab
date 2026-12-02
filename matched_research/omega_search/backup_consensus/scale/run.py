"""Separate which targets get the uncertainty bonus from the size of that bonus."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "unit_risk"))
from replicate import make_provider, run
from weights import target_weights

spec = importlib.util.spec_from_file_location("disjoint_backup", HERE.parent / "weights.py")
disjoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(disjoint)


def matched_weight(method, matrix, bought, labels):
    u = target_weights(matrix, bought, labels, "bootstrap") - 1
    s = disjoint.target_weights(matrix, bought, labels, "backup_consensus") - 1
    source, match = (u,s) if method == "bootstrap_small" else (s,u)
    if source.sum() == 0:
        return np.ones(len(source))
    return 1 + source * (match.sum() / source.sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank","archive","human"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("seed", type=int, choices=(20261221,20261222))
    cli.add_argument("output", type=Path)
    a=cli.parse_args()
    provider=make_provider(a.bank,a.archive,a.seed,a.output.with_suffix(".json"))
    run(a.bank,a.archive,a.human,a.seed,a.output,methods=("bootstrap_small","consensus_restored"),
        extra_weight=matched_weight,synthetic_labels=provider)
