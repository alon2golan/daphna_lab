"""Check the four candidates and their references against the full paired experiment grid."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path


SETTINGS = ("clean", "cifar100n", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50")
BUDGETS = set(range(400, 2001, 100))
STUDIES = (
    ("accuracy.csv", ("risk_only", "split_js", "maxherding", "uherding", "js", "broadcast_js", "bootstrap"), ("mlp", "one_nn")),
    ("published.csv", ("npc_additive", "npc_risk_only", "npc", "weighted_npc", "probcover"), ("released_linear", "one_nn_all", "one_nn_kept")),
)


def audit(directory):
    fingerprints = {}
    missing = {}
    for filename, methods, readouts in STUDIES:
        measured = defaultdict(set)
        with (directory / filename).open() as handle:
            for row in csv.DictReader(handle):
                setting, method, budget = row["condition"], row["method"], int(row["budget"])
                if setting not in SETTINGS or method not in methods or budget not in BUDGETS:
                    continue
                fingerprint = row["annotation_sha256"]
                if len(fingerprint) != 64 or fingerprints.setdefault(setting, fingerprint) != fingerprint:
                    raise ValueError(f"Different annotation vectors for {setting}")
                if not all(isfinite(float(row[k])) and 0 <= float(row[k]) <= 100 for k in readouts):
                    raise ValueError(f"Invalid accuracy for {setting}/{method}/{budget}")
                done = measured[setting, method]
                if budget in done:
                    raise ValueError(f"Duplicate result for {setting}/{method}/{budget}")
                done.add(budget)
        for setting in SETTINGS:
            for method in methods:
                remaining = BUDGETS - measured[setting, method]
                if remaining:
                    missing[setting, method] = sorted(remaining)
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with verified accuracy.csv and published.csv exports")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    gaps = audit(args.directory)
    for (setting, method), budgets in gaps.items():
        print(setting, method, f"all {len(BUDGETS)}" if len(budgets) == len(BUDGETS) else ",".join(map(str, budgets)))
    print(f"{len(gaps)} trajectories with missing readouts, {sum(map(len, gaps.values()))} missing checkpoints")
    raise SystemExit(int(args.require_complete and bool(gaps)))
