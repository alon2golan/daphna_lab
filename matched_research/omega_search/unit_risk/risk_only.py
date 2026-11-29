"""Remove the constant coverage offset from the bootstrap-uncertainty weight."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gain"))
from pilot_gain import run, target_weights

def risk_weight(method, similarity, acquired, observed):
    if method != "risk_only":
        raise ValueError(method)
    u = target_weights(similarity, acquired, observed, "bootstrap") - 1
    return u if np.any(u > 0) else np.ones(len(u))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        p.add_argument(name, type=Path)
    p.add_argument("seed", choices=(20261129,20261130,20261201), type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.bank, args.archive, args.human, args.seed, args.output,
        methods=("risk_only",), extra_weight=risk_weight)
