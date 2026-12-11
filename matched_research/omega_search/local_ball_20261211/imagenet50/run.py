"""Evaluate one acquisition order on the original ImageNet50 splits and classifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import grid
import os

SOURCE = Path("/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208")
ROOT = Path(__file__).resolve().parent
METHOD = os.environ.get("IMAGENET_SELECTOR", "local_ball")
CURVES = {"radius_outer_bootstrap_exp": "exp", "radius_outer_bootstrap_log": "log"}
if METHOD not in ("local_ball", "density_vote", *CURVES):
    raise ValueError(f"Unknown selector {METHOD}")
BUDGETS = tuple(range(100, 1401, 100))
REFERENCES = ("maxherding", "probcover", "uherding", "npc", "weighted_npc")
PIN = "9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def select_curve(index, replay=False):
    from scipy.sparse import load_npz
    from uncertainty_curve import acquire_curve

    c = grid.CONDS[index]
    eligible = np.load(SOURCE/"inputs/eligible.npy")
    matrix = np.load(SOURCE/"geometry/rbf.npy", mmap_mode="r")
    graph = load_npz(SOURCE/"geometry/radius.npz")
    assert matrix.shape == graph.shape == (len(eligible), len(eligible))
    first = np.load(SOURCE/"geometry/probcover_order.npy")[:100]
    hashes = json.loads((SOURCE/"inputs/annotation_hashes.json").read_text())
    noise = SOURCE/"inputs"/f"{c}.npy"
    oracle = grid.worker.AcquiredOracle(noise, eligible, hashes[c])
    def observe(local):
        return oracle.query(eligible[local])
    with np.load(SOURCE/"orders"/c/"radius_outer_bootstrap.npz") as reference:
        np.testing.assert_array_equal(first, reference["local"][:100])
        np.testing.assert_array_equal(np.load(noise)[eligible[first]], reference["known"][:100])
        if replay:
            local, known = acquire_curve(matrix, graph, SOURCE/"geometry/cache", "linear",
                                         first, observe, max_budget=200)
            np.testing.assert_array_equal(local, reference["local"][:200])
            np.testing.assert_array_equal(known, reference["known"][:200])
            print("Exact clean-control replay passed for 200 acquired rows and labels", flush=True)
            return
    local, known = acquire_curve(matrix, graph, SOURCE/"geometry/cache", CURVES[METHOD],
                                 first, observe, max_budget=BUDGETS[-1])
    assert len(local) == len(np.unique(local)) == BUDGETS[-1]
    assert 0 <= local.min() <= local.max() < len(eligible)
    np.testing.assert_array_equal(local[:100], first)
    np.testing.assert_array_equal(known, np.load(noise)[eligible[local]])
    dest = ROOT/"orders"/c
    dest.mkdir(parents=True, exist_ok=True)
    grid.worker.study.save_npz(dest/(METHOD+".npz"), rows=eligible[local], local=local, known=known)


def select():
    matrix = np.load(SOURCE/"geometry/rbf.npy", mmap_mode="r")
    eligible = np.load(SOURCE/"inputs/eligible.npy")
    assert matrix.shape == (len(eligible), len(eligible))
    if METHOD == "density_vote":
        from density_vote import select_order
        from scipy.sparse import load_npz
        graph = load_npz(SOURCE/"geometry/radius.npz").tocsr()
        assert graph.shape == matrix.shape
        order = select_order(matrix, graph, batch_size=100, max_budget=BUDGETS[-1])
    else:
        from local_ball import select_order
        order = select_order(matrix, cache_dir=SOURCE/"geometry/cache",
                             batch_size=100, max_budget=BUDGETS[-1])
    local = np.asarray(order)
    assert local.dtype.kind in "iu" and local.shape == (BUDGETS[-1],)
    assert len(np.unique(local)) == len(local) and 0 <= local.min() <= local.max() < len(eligible)
    rows = eligible[local]
    np.save(ROOT/"order.npy", local)
    hashes = json.loads((SOURCE/"inputs/annotation_hashes.json").read_text())
    for c in grid.CONDS:
        path = SOURCE/"inputs"/f"{c}.npy"
        assert grid.digest(path) == hashes[c]
        dest = ROOT/"orders"/c
        dest.mkdir(parents=True, exist_ok=True)
        grid.worker.study.save_npz(dest/(METHOD+".npz"), rows=rows, local=local, known=np.load(path)[rows])


def fit(index):
    # The original fitter enforces its previous 2,000-label trajectory length.
    # Adapt only that length check, keeping the scored sample construction, MLP, and 1NN identical.
    raw = Path(grid.__file__).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PIN
    old = "assert len(rows) == 2000 or"
    assert raw.decode().count(old) == 1
    namespace = dict(grid.__dict__)
    exec(compile(raw.decode().replace(old, "assert len(rows) == 1400 or"),
                 grid.__file__, "exec"), namespace)
    namespace.update(ROOT=ROOT, BUDGETS=BUDGETS, ARMS=(METHOD,))
    namespace["fit"](index)


def collect():
    with (SOURCE/"accuracy.csv").open() as f:
        refs = {(row["condition"], row["method"], int(row["budget"])): row for row in csv.DictReader(f)}
    results, pairs = [], []
    for c in grid.CONDS:
        with (ROOT/"trajectories"/f"{c}_{METHOD}"/"accuracy.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(row["budget"]) for row in rows] == list(BUDGETS)
        for row in rows:
            assert int(row["test_count"]) == 2500 and row["seed"] == "0" and row["condition"] == c
            b = int(row["budget"])
            results.append(row)
            for method in (("radius_outer_bootstrap",) if METHOD in CURVES else REFERENCES):
                ref = refs[c,method,b]
                assert row["annotation_sha256"] == ref["annotation_sha256"] and row["seed"] == ref["seed"]
                pairs.append(dict(condition=c, budget=b, method=METHOD, reference=method, seed=0,
                             mlp=float(row["mlp"]), reference_mlp=float(ref["mlp"]),
                             mlp_gain=float(row["mlp"])-float(ref["mlp"]),
                             one_nn=float(row["one_nn"]), reference_one_nn=float(ref["one_nn"]),
                             one_nn_gain=float(row["one_nn"])-float(ref["one_nn"])))
    grid.base.write(ROOT/"accuracy.csv", results)
    grid.base.write(ROOT/"paired.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("select", "fit", "collect", "check"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "check":
        select_curve(grid.CONDS.index("clean"), replay=True)
    elif args.action == "fit":
        fit(args.index)
    elif args.action == "select" and METHOD in CURVES:
        select_curve(args.index)
    else:
        globals()[args.action]()
