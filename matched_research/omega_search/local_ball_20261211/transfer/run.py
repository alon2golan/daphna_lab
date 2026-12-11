"""Apply the fixed local-ball selector to aligned CIFAR-100 encoder archives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import study_transfer as native
from local_ball import select_order

P = native.native.PROJECTS
CAMPAIGN = P / "cifar100_local_ball_20261211"
ARCHIVE = P / "cifar100_covsplit_20261208"
ARM = "local_ball"
BUDGETS = tuple(range(100, 1401, 100))
CONDITIONS = native.native.CONDITIONS


def read(path):
    return json.loads(path.read_text())


def prepare(root, source):
    original = native.worker.checked_plan(source)
    proof = read(source / "geometry/identity.json")
    provenance = read(source / "inputs/provenance.json")
    files = provenance["files"]
    for split, key in (("train","feature_sha"),("test","test_sha")):
        assert proof[key] == native.digest(Path(files[split+".features"]))
    assert proof["eligible_sha"] == native.digest(source/"inputs/eligible.npy")
    assert proof["rbf"] == native.digest(source/"geometry/rbf.npy")
    assert proof["rbf"] == read(source/"geometry/cache/cache.json")["rbf_sha256"]
    np.testing.assert_array_equal(np.load(files["train.labels"]), np.load(native.native.HUMAN/"clean.npy"))
    assert original["noises"]["cifar100n"]["observed_sha256"] == native.native.HUMAN_HASH
    assert native.digest(Path(original["noises"]["cifar100n"]["observed_path"])) == native.native.HUMAN_HASH
    for name in ("inputs", "geometry", "manifest.json"):
        dest = root/name
        if not dest.exists():
            dest.symlink_to((source/name).resolve())
        assert dest.resolve() == (source/name).resolve()
    tasks = []
    for condition in CONDITIONS:
        baseline = next(t for t in original["tasks"] if t["condition"] == condition and t["method"] == "maxherding")
        tasks.append(dict(baseline, method=ARM, id=f"{condition}_{ARM}"))
    plan = dict(original, methods=[ARM], tasks=tasks, budgets=list(BUDGETS), requested_evaluations=len(tasks)*len(BUDGETS))
    native.worker.write(root/"plan.json", plan)
    native.worker.checked_plan(root)
    matrix = np.load(source/"geometry/rbf.npy", mmap_mode="r")
    chosen = np.asarray(select_order(matrix, cache_dir=source/"geometry/cache", batch_size=100, max_budget=BUDGETS[-1]), dtype=np.int64)
    assert chosen.shape == (BUDGETS[-1],) and np.unique(chosen).size == len(chosen)
    eligible = np.load(root/"inputs/eligible.npy")
    assert chosen.min() >= 0 and chosen.max() < len(eligible)
    path = native.history_path("geometry", ARM)
    path.parent.mkdir(parents=True, exist_ok=True)
    native.worker.study.save_npz(path, local=chosen, rows=eligible[chosen], known=np.empty(0,int))
    print("Verified acquisition", root.name, len(chosen), flush=True)


def collect(root, source):
    plan = native.worker.checked_plan(root)
    rows = []
    for condition in CONDITIONS:
        for method in (ARM, "maxherding", "probcover", "uherding", "npc", "weighted_npc"):
            run = root if method == ARM else source
            path = run / "trajectories" / f"{condition}_{method}" / "accuracy.csv"
            with path.open() as f:
                group = [r for r in csv.DictReader(f) if int(r["budget"]) in BUDGETS]
            assert [int(r["budget"]) for r in group] == list(BUDGETS)
            for r in group:
                assert (r["condition"], r["method"], int(r["seed"]),r["annotation_sha256"]) == (
                    condition, method, plan["seed"], plan["noises"][condition]["observed_sha256"])
                assert len(r["membership_key"]) == 64 and all(0 <= float(r[k]) <= 100 for k in ("mlp","one_nn"))
            rows.extend(group)
    native.write(root/"accuracy.csv", rows)
    print("Verified", len(rows), "encoder/condition/budget/method rows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("encoder", choices=("simclr", "barlow", "moco"))
    cli.add_argument("stage", choices=("prepare", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    root, source = CAMPAIGN/"transfer"/args.encoder, ARCHIVE/args.encoder
    native.ROOT = root
    native.BLIND = (ARM,)
    native.INDEPENDENT_START = (ARM,)
    native.BUDGETS = BUDGETS
    native.BANK = Path(read(source/"inputs/provenance.json")["files"]["test.labels"]).parent
    if args.stage == "prepare":
        prepare(root, source)
    elif args.stage == "fit":
        native.evaluate(args.index, "full")
    else:
        collect(root, source)
