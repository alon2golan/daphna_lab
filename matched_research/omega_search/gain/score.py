"""Validate the matched pilot grid and summarize paired test accuracy differences."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (20261129, 20261130, 20261201)
CONDITIONS = ("clean", "sym20", "sym30", "sym50", "asym20", "asym30", "asym50", "cifar100n")
BUDGETS = (400, 800, 1200, 1600, 2000)
METHODS = ("maxherding", "second", "bootstrap", "gain")


def load():
    accuracies = {}
    shared_start = defaultdict(set)
    pool_hashes = defaultdict(set)
    for seed in SEEDS:
        path = ROOT / f"pilot_{seed}.csv"
        with path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                method, cond, budget = row["method"], row["condition"], int(row["budget"])
                key = seed, cond, budget, method
                if int(row["pool_seed"]) != seed or key in accuracies:
                    raise ValueError(f"Repeated or mismatched result in {path}: {key}")
                accuracies[key] = float(row["one_nn"])
                pool_hashes[seed].add(row["pool_sha256"])
                if budget == 100:
                    shared_start[seed].add(row["acquired_order_sha256"])
    assert all(len(x) == 1 for x in (*shared_start.values(), *pool_hashes.values()))
    assert len(accuracies) == len(SEEDS)*len(METHODS)*len(CONDITIONS)*20
    # Reproduce archived development scores from the independently run pilot.
    with (ROOT.parent / "weights/pilot.csv").open() as f:
        for row in csv.DictReader(f):
            key = SEEDS[0], row["condition"], int(row["budget"]), row["method"]
            assert abs(accuracies[key]-float(row["1nn_accuracy_percent"])) < 1e-8
    return accuracies


if __name__ == "__main__":
    a = load()
    for cond in CONDITIONS:
        print(cond)
        for ref in ("maxherding", "bootstrap", "second"):
            deltas = [[a[seed, cond, b, "gain"] - a[seed, cond, b, ref] for b in BUDGETS] for seed in SEEDS]
            merged = sum(deltas, [])
            print(f"  vs {ref:10s} {mean(merged):+.2f} pp, {sum(x>1e-8 for x in merged)}/15 wins; "
                  f"by pool {', '.join(f'{mean(d):+.2f}' for d in deltas)}")
