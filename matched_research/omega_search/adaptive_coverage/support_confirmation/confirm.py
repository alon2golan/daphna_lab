"""Replay one frozen, label-free hard-support history on independent native folds."""
import argparse
import csv
from pathlib import Path

import numpy as np

import run_confirm as paired


ROOT = Path(__file__).resolve().parent
ORIGINAL = paired.P / "cifar100_residual_support_20261203"
ORDER = ORIGINAL / "geometry_uncovered_support.npz"
ORDER_SHA = "52e8de30b84d237ffe6696b9485b586e709859ada6c4ad90784b16b0ac379f0a"
METHOD = "uncovered_support"
CONDITIONS = ("clean", "cifar100n", "sym20", "sym30", "sym40", "sym50",
              "asym20", "asym30", "asym40", "asym50")
TASKS = [("primary", draw, "asym40") for draw in paired.SEEDS]
TASKS += [("five", head, c) for head in paired.HEADS for c in CONDITIONS]


def purchased_rows(eligible):
    if paired.NATIVE.a.manifests.file_hash(ORDER) != ORDER_SHA:
        raise ValueError("Frozen hard-support history changed")
    with np.load(ORDER) as h:
        rows = h["rows"]
        np.testing.assert_array_equal(eligible[h["local"]], rows)
        if h["known"].size or rows.shape != (2000,) or len(np.unique(rows)) != 2000:
            raise ValueError("Expected the original label-free 2,000 purchases")
    with np.load(ORIGINAL / "uniform/after_0000.npz") as warm:
        np.testing.assert_array_equal(rows[:100], eligible[warm["local_indices"]])
    return rows


def collect(only_nn, history=None):
    suffix = "_one_nn.csv" if only_nn else ".csv"
    output = []
    for kind, seed, condition in TASKS:
        _, dest = paired.roots(kind, seed)
        path = dest / (condition + suffix)
        if not path.exists():
            continue
        with path.open() as f:
            records = list(csv.DictReader(f))
        plan = paired.NATIVE.checked_plan(dest)
        eligible = np.load(dest / "inputs/eligible.npy")
        rows = purchased_rows(eligible) if history is None else history(kind, seed, condition, eligible)
        noise = plan["noises"][condition]
        labels = paired.NATIVE.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"]).query(rows)
        budgets = list(range(100, 2001, 100)) if kind == "primary" else [400, 800, 1200, 1600, 2000]
        if [int(r["budget"]) for r in records] != budgets:
            raise ValueError(f"Incomplete accuracy table {path}")
        for r, b in zip(records, budgets):
            if (r["method"], r["condition"], int(r["seed"]), r["annotation_sha256"], r["membership_key"]) != (
                METHOD, condition, plan["seed"], noise["observed_sha256"],
                paired.NATIVE.study.membership_key(rows[:b], labels[:b])
            ):
                raise ValueError(f"Unmatched checkpoint in {path}")
            r["replicate"] = paired.SEEDS.index(seed)+1 if kind == "primary" else paired.HEADS.index(seed)+1
            output.append(r)
    if output:
        target = ROOT / ("one_nn.csv" if only_nn else "accuracy.csv")
        tmp = target.with_suffix(".pending")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
        tmp.replace(target)
    print(len(output), "verified independent checkpoints", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "replay", "fit", "collect", "collect-nn"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    paired.ROOT, paired.ORIGINAL, paired.METHOD = ROOT, ORIGINAL, METHOD
    paired.TASKS, paired.purchased_rows = TASKS, purchased_rows
    if args.action == "prepare":
        paired.prepare()
        purchased_rows(np.load(ORIGINAL / "inputs/eligible.npy"))
    elif args.action in ("replay", "fit"):
        paired.fit(args.index, args.action == "replay")
    else:
        collect(args.action == "collect-nn")
