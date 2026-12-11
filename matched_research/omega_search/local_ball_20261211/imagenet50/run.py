"""Evaluate one acquisition order on the original ImageNet50 splits and classifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import grid
from local_ball import select_order

SOURCE = Path("/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208")
ROOT = Path(__file__).resolve().parent
METHOD = "local_ball"
BUDGETS = tuple(range(100, 1401, 100))
REFERENCES = ("maxherding", "probcover", "uherding", "npc", "weighted_npc")
PIN = "9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def select():
    matrix = np.load(SOURCE/"geometry/rbf.npy", mmap_mode="r")
    eligible = np.load(SOURCE/"inputs/eligible.npy")
    assert matrix.shape == (len(eligible), len(eligible))
    local = np.asarray(select_order(matrix, cache_dir=SOURCE/"geometry/cache",
                                    batch_size=100, max_budget=BUDGETS[-1]))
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
            for method in REFERENCES:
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
    parser.add_argument("action", choices=("select", "fit", "collect"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    fit(args.index) if args.action == "fit" else globals()[args.action]()
