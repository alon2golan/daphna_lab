"""Evaluate both published-code weights on the released comparator's existing folds."""
import argparse
import csv
from pathlib import Path

import numpy as np

import hard_audit
import run_confirm as paired


ROOT = Path(__file__).resolve().parent
WEIGHT_RUN = paired.P/"cifar100_released_weight_only_20261203"
PAPER_RUN = paired.P/"cifar100_published_uherding_byol_20261203"
METHODS = ("released_uherding_support", "released_uherding_unit")
TASKS = [("primary", draw, "asym40") for draw in paired.SEEDS]
TASKS += [("five", head, c) for head in paired.HEADS for c in ("clean", "cifar100n", "asym40")]
HUMAN_SHA = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def setup(method):
    paired.ROOT = hard_audit.ROOT = ROOT/method
    paired.METHOD = hard_audit.METHOD = method
    paired.TASKS = hard_audit.TASKS = TASKS
    paired.ORIGINAL = WEIGHT_RUN


def prepare():
    worker = paired.NATIVE
    original = worker.checked_plan(WEIGHT_RUN)
    inputs = worker.source.read(WEIGHT_RUN/"inputs/provenance.json")
    np.testing.assert_array_equal(np.load(inputs["files"]["train.labels"]),
                                  np.load(paired.P/"cifar100n_expansion_20261129/inputs/clean.npy"))
    if worker.a.manifests.file_hash(inputs["files"]["test.labels"]) != inputs["sha256"]["test.labels"]:
        raise ValueError("Changed clean test labels")
    for method in METHODS:
        setup(method)
        paired.prepare()
        draws = {original["noises"]["asym40"]["observed_sha256"]}
        for kind, seed, condition in TASKS:
            plan = worker.checked_plan(paired.roots(kind, seed)[1])
            if kind == "primary":
                draws.add(plan["noises"][condition]["observed_sha256"])
            if plan["noises"].get("cifar100n") and plan["noises"]["cifar100n"]["observed_sha256"] != HUMAN_SHA:
                raise ValueError("Changed official human vector")
        if len(draws) != 3:
            raise ValueError("The two synthetic confirmation draws should both be new")
    # Recompute the otherwise label-independent unit order also on the fixed human vector.
    extra = ROOT/METHODS[1]/"human_geometry"
    extra.mkdir(parents=True, exist_ok=True)
    if not (extra/"inputs").exists():
        (extra/"inputs").symlink_to(WEIGHT_RUN/"inputs", target_is_directory=True)
    worker.write(extra/"plan.json", original)


def order(kind, seed, condition, eligible):
    method = paired.METHOD
    if condition == "asym40":
        draw = seed if kind == "primary" else paired.SEEDS[paired.HEADS.index(seed)]
        source = ROOT/method/"primary"/str(draw)
    elif condition == "cifar100n" and method == METHODS[1]:
        source = ROOT/method/"human_geometry"
    else:
        source = WEIGHT_RUN
    folder = source/"orders"/f"{condition}_{method}"
    target = paired.roots(kind, seed)[1]
    worker = paired.NATIVE
    np.testing.assert_array_equal(eligible, np.load(source/"inputs/eligible.npy"))
    source_noise = worker.checked_plan(source)["noises"][condition]
    noise = worker.checked_plan(target)["noises"][condition]
    if noise["observed_sha256"] != source_noise["observed_sha256"]:
        raise ValueError("Draw differs between the selection and the head")
    if worker.source.read(folder/"complete.json")["rows"] != 2000:
        raise ValueError("Missing a full released-code trajectory")
    oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    local = np.empty(0, dtype=np.int64)
    for budget in range(100, 2001, 100):
        path = Path(f"query_{budget:04d}/history.npz")
        with np.load(folder/path) as h, np.load(WEIGHT_RUN/"orders"/f"clean_{method}"/path) as anchor:
            np.testing.assert_array_equal(local, h["previous"])
            for key in ("previous", "candidate", "picked", "weight_sha"):
                np.testing.assert_array_equal(h[key], anchor[key])
            np.testing.assert_allclose(h["bandwidth"], anchor["bandwidth"], rtol=2e-6, atol=1e-7)
            new = h["picked"]
            np.testing.assert_array_equal(oracle.query(eligible[new]), h["answers"])
        local = np.r_[local, new]
    if len(np.unique(local)) != 2000:
        raise ValueError("Repeated queries")
    with np.load(PAPER_RUN/"released_first_batch.npz") as cold:
        np.testing.assert_array_equal(cold["picked"], local[:100])
    return eligible[local]


def collect(only_nn):
    filename = "one_nn.csv" if only_nn else "accuracy.csv"
    rows = []
    for method in METHODS:
        setup(method)
        hard_audit.collect(only_nn, order)
        with (paired.ROOT/filename).open() as f:
            arm = list(csv.DictReader(f))
        if len(arm) != 70 or {r["method"] for r in arm} != {method}:
            raise ValueError("Expected 70 matched checkpoints for each weight")
        rows.extend(arm)
    dest = ROOT/filename
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "replay", "fit", "collect", "collect-nn"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action.startswith("collect"):
        collect(args.action == "collect-nn")
    else:
        arm, index = divmod(args.index, len(TASKS))
        setup(METHODS[arm])
        kind, seed, condition = TASKS[index]
        paired.purchased_rows = lambda eligible: order(kind, seed, condition, eligible)
        eligible = np.load(WEIGHT_RUN/"inputs/eligible.npy")
        with np.load(PAPER_RUN/"released_first_batch.npz") as paper:
            first = eligible[paper["picked"]]
        paired.fit(index, args.action == "replay", original_first=first)
