"""Apply an acquisition selector to aligned CIFAR-100 encoder archives."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import study_transfer as native
from scipy.sparse import load_npz

P = native.native.PROJECTS
ARCHIVE = P / "cifar100_covsplit_20261208"
ARM = os.environ.get("TRANSFER_SELECTOR", "local_ball")
CURVE = ARM in ("radius_outer_bootstrap_exp", "radius_outer_bootstrap_log")
if ARM not in ("local_ball", "density_vote") and not CURVE:
    raise ValueError(f"Unknown transfer selector {ARM}")
CAMPAIGN = P / f"cifar100_{ARM}_20261211"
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
    if CURVE:
        curve(root, source, "clean", shape="linear", budget=200)
        return
    matrix = np.load(source/"geometry/rbf.npy", mmap_mode="r")
    if ARM == "density_vote":
        from density_vote import select_order
        radius_path = source/"geometry/radius.npz"
        assert native.digest(radius_path) == proof["radius"] and proof["radius_distance"] == .65
        graph = load_npz(radius_path).tocsr()
        assert graph.shape == matrix.shape and graph.nnz == proof["edges"]
        chosen = select_order(matrix, graph, batch_size=100, max_budget=BUDGETS[-1])
    else:
        from local_ball import select_order
        chosen = select_order(matrix, cache_dir=source/"geometry/cache", batch_size=100, max_budget=BUDGETS[-1])
    chosen = np.asarray(chosen)
    assert chosen.dtype.kind in "iu"
    assert chosen.shape == (BUDGETS[-1],) and np.unique(chosen).size == len(chosen)
    eligible = np.load(root/"inputs/eligible.npy")
    assert chosen.min() >= 0 and chosen.max() < len(eligible)
    path = native.history_path("geometry", ARM)
    path.parent.mkdir(parents=True, exist_ok=True)
    native.worker.study.save_npz(path, local=chosen, rows=eligible[chosen], known=np.empty(0,int))
    print("Verified acquisition", root.name, len(chosen), flush=True)


def curve(root, source, condition, shape, budget):
    from uncertainty_curve import acquire_curve

    noise = native.worker.checked_plan(root)["noises"][condition]
    eligible = np.load(root/"inputs/eligible.npy")
    geometry = source/"geometry"
    proof = read(geometry/"identity.json")
    radius_path = geometry/"radius.npz"
    assert native.digest(radius_path) == proof["radius"] and proof["radius_distance"] == .65
    graph = load_npz(radius_path).tocsr()
    matrix = np.load(geometry/"rbf.npy", mmap_mode="r")
    assert graph.shape == matrix.shape and graph.nnz == proof["edges"]
    with np.load(source/"orders"/condition/"radius_outer_bootstrap.npz") as old:
        control = old["local"][:budget].copy()
        np.testing.assert_array_equal(old["rows"][:budget], eligible[control])
    def oracle():
        return native.worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    observed = oracle()
    chosen, labels = acquire_curve(matrix, graph, geometry/"cache", shape, control[:100],
                                   lambda indices: observed.query(eligible[indices]), max_budget=budget)
    assert len(chosen) == len(np.unique(chosen)) == budget
    assert chosen.min() >= 0 and chosen.max() < len(eligible)
    np.testing.assert_array_equal(labels, oracle().query(eligible[chosen]))
    if shape == "linear":
        np.testing.assert_array_equal(chosen, control)
        print("Verified clean linear replay", root.name, budget, flush=True)
    else:
        np.testing.assert_array_equal(chosen[:100], control[:100])
        path = native.history_path(condition, ARM)
        path.parent.mkdir(parents=True, exist_ok=True)
        native.worker.study.save_npz(path, rows=eligible[chosen], local=chosen, known=labels)


def collect(root, source):
    plan = native.worker.checked_plan(root)
    rows = []
    for condition in CONDITIONS:
        methods = (ARM, "maxherding", "probcover", "uherding", "npc", "weighted_npc")
        for method in methods + (("radius_outer_bootstrap",) if CURVE else ()):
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
    cli.add_argument("stage", choices=("prepare", "select", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    root, source = CAMPAIGN/"transfer"/args.encoder, ARCHIVE/args.encoder
    native.ROOT = root
    native.BLIND = () if CURVE else (ARM,)
    native.INDEPENDENT_START = (ARM,)
    native.BUDGETS = BUDGETS
    native.BANK = Path(read(source/"inputs/provenance.json")["files"]["test.labels"]).parent
    if args.stage == "prepare":
        prepare(root, source)
    elif args.stage == "select":
        assert CURVE
        curve(root, source, CONDITIONS[args.index], ARM.rsplit("_", 1)[1], BUDGETS[-1])
    elif args.stage == "fit":
        native.evaluate(args.index, "full")
    else:
        collect(root, source)
