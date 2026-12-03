"""Use the pinned released selector on new observations and the original paired head."""
import argparse
from pathlib import Path

import numpy as np

import hard_audit
import release_adapter as release
import run_confirm as paired


ROOT = Path(__file__).resolve().parent
PUBLISHED = paired.P / "cifar100_published_uherding_byol_20261203"
METHOD = release.METHOD
TASKS = [("primary", draw, "asym40") for draw in paired.SEEDS]
TASKS += [("five", head, c) for head in paired.HEADS for c in ("clean", "cifar100n", "asym40")]


def order(kind, seed, condition, eligible):
    target = paired.roots(kind, seed)[1]
    if condition in ("clean", "cifar100n"):
        source = PUBLISHED
    else:
        draw = seed if kind == "primary" else paired.SEEDS[paired.HEADS.index(seed)]
        source = paired.roots("primary", draw)[1]
    plan = paired.NATIVE.checked_plan(source)
    np.testing.assert_array_equal(eligible, np.load(source / "inputs/eligible.npy"))
    noise = plan["noises"][condition]
    if noise["observed_sha256"] != paired.NATIVE.checked_plan(target)["noises"][condition]["observed_sha256"]:
        raise ValueError("Acquisition and head must use the same annotation vector")
    folder = source / "trajectories" / f"{condition}_{METHOD}"
    local = np.empty(0, dtype=np.int64)
    known = np.empty(0, dtype=np.int64)
    oracle = paired.NATIVE.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    for budget in range(100, 2001, 100):
        with np.load(folder / f"query_{budget:04d}/history.npz") as previous:
            np.testing.assert_array_equal(previous["previous"], local)
            new = previous["picked"]
            answers = oracle.query(eligible[new])
            np.testing.assert_array_equal(answers, previous["answers"])
        local, known = np.r_[local, new], np.r_[known, answers]
        key = paired.NATIVE.study.membership_key(eligible[local], known)
        score = paired.NATIVE.source.read(folder / f"budget_{budget:04d}/metrics.json")
        if (len(np.unique(local)), score["membership_key"], score["full_test_count"]) != (budget, key, 10000):
            raise ValueError(f"Unmatched released selection or fit at {budget}")
    with np.load(PUBLISHED / "released_first_batch.npz") as cold:
        np.testing.assert_array_equal(local[:100], cold["picked"])
    return eligible[local]


def prepare():
    if paired.NATIVE.a.manifests.file_hash(Path(release.__file__)) != "11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275":
        raise ValueError("Expected the previously audited U-Herding adapter")
    release.verified_source()
    paired.prepare()
    inputs = paired.NATIVE.source.read(PUBLISHED / "inputs/provenance.json")
    clean = inputs["files"]["train.labels"]
    if paired.NATIVE.a.manifests.file_hash(Path(clean)) != inputs["sha256"]["train.labels"]:
        raise ValueError("Unexpected clean feature-bank labels")
    np.testing.assert_array_equal(np.load(clean), np.load(release.HUMAN / "clean.npy"))
    if paired.NATIVE.a.manifests.file_hash(release.HUMAN / "human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Unexpected official human fine-label vector")
    for head in paired.HEADS:
        _, dest = paired.roots("five", head)
        rows = np.load(dest / "inputs/eligible.npy")
        for c in ("clean", "cifar100n"):
            order("five", head, c, rows)
    original = paired.NATIVE.checked_plan(PUBLISHED)
    for draw in paired.SEEDS:
        _, dest = paired.roots("primary", draw)
        plan = paired.NATIVE.checked_plan(dest)
        if (plan["seed"], plan["epochs"], plan["budgets"]) != (0, 300, original["budgets"]):
            raise ValueError("Changed primary head or budget schedule")
        if plan["noises"]["asym40"]["observed_sha256"] == original["noises"]["asym40"]["observed_sha256"]:
            raise ValueError("Expected an independently redrawn annotation vector")
        for name in ("authors", "released_first_batch.npz"):
            link = dest / name
            if not link.exists():
                link.symlink_to(PUBLISHED / name, target_is_directory=(name == "authors"))
            if link.resolve() != (PUBLISHED / name).resolve():
                raise ValueError(f"Changed published dependency {name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "acquire", "fit", "collect", "collect-nn", "replay"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    paired.ROOT = hard_audit.ROOT = ROOT
    paired.ORIGINAL = PUBLISHED
    paired.METHOD = hard_audit.METHOD = METHOD
    paired.TASKS = hard_audit.TASKS = TASKS
    if args.action == "prepare":
        prepare()
    elif args.action == "acquire":
        release.ROOT = paired.roots("primary", paired.SEEDS[args.index])[1]
        release.run(0)
    elif args.action in ("fit", "replay"):
        kind, seed, c = TASKS[args.index]
        paired.purchased_rows = lambda eligible: order(kind, seed, c, eligible)
        with np.load(PUBLISHED / "released_first_batch.npz") as saved:
            first = np.load(PUBLISHED / "inputs/eligible.npy")[saved["picked"]]
        paired.fit(args.index, args.action == "replay", original_first=first)
    else:
        hard_audit.collect(args.action == "collect-nn", order)
