"""Run all CovHerding comparisons on a separately aligned CIFAR-100 feature bank."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

import study_transfer as base

ROOT = Path(os.environ["TRANSFER_ROOT"])
ARCHIVE = base.native.PROJECTS / "cifar100_barlow_support_20261203"
ENCODERS = {
    "barlow": ("barlow_twins", base.TRAIN_SHA, base.TEST_SHA),
    "moco": ("mocov2plus", "77da9a219ef15bb11aba801bfed38a06971e83a204ca383bd07702216be9771b",
             "42ca2353b3203126eba93526ce2042df762eb73884e032a88731533957c84419"),
}
CURRENT = ("maxherding", "uncovered_support", "probcover", "uherding",
           "inner_bootstrap_support", "outer_bootstrap_support", "npc", "weighted_npc")
NEW = tuple(f"{family}_{variant}" for family in ("gaussian", "radius") for variant in
            ("count", "inner_bootstrap", "outer_bootstrap", "inner_lc5", "outer_lc5")) + (
                "hybrid_inner_lc5", "hybrid_outer_lc5")
from split_rules import LITERAL_METHODS

ENCODER_KEY = ROOT.name.removesuffix("_literal")
LITERAL = ROOT.name.endswith("_literal")
METHODS = LITERAL_METHODS if LITERAL else CURRENT + NEW


def configure():
    if ENCODER_KEY == "simclr":
        base.BANK = ROOT.parent / "simclr_bank"
        alignment = json.loads((base.BANK/"alignment.json").read_text())
        bank = "simclr"
        base.TRAIN_SHA = alignment["train"]["features"]
        base.TEST_SHA = alignment["test"]["features"]
    else:
        bank, base.TRAIN_SHA, base.TEST_SHA = ENCODERS[ENCODER_KEY]
        base.BANK = base.BANK.with_name("cifar-100_" + bank)
    base.ROOT = ROOT
    base.ENCODER = bank
    base.METHODS = METHODS
    base.SCREEN = base.BUDGETS
    base.INDEPENDENT_START = ("npc", "weighted_npc", "probcover", *(m for m in NEW if m.startswith("radius_")))


def prepare():
    base.prepare()
    if LITERAL or ENCODER_KEY == "barlow":
        path = ROOT / "geometry"
        if not path.exists():
            geometry_root = ROOT.parent / ENCODER_KEY if LITERAL else ARCHIVE
            path.symlink_to(geometry_root / "geometry", target_is_directory=True)
        proof = base.worker.source.read(path / "identity.json")
        assert proof["feature_sha"] == base.TRAIN_SHA and proof["test_sha"] == base.TEST_SHA
        assert proof["eligible_sha"] == base.digest(ROOT / "inputs/eligible.npy")
    else:
        base.geometry()


def select(index):
    plan = base.worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    c, m = task["condition"], task["method"]
    path = base.history_path(c, m)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    old = ARCHIVE / path.relative_to(ROOT)
    if ROOT.name == "barlow" and m in CURRENT and old.is_file():
        path.symlink_to(old)
        return
    if m in CURRENT:
        if m in ("npc","weighted_npc"):
            raise ValueError("NPC selector must provide these histories")
        base.CPU = [(c,m)]
        if m == "uherding":
            base.select(base.native.CONDITIONS.index(c), margin=True)
        else:
            base.select(0)
        return

    from split_rules import METHODS as algorithm_methods, acquire
    assert set(algorithm_methods) == set(NEW)
    loc = ROOT / "geometry"
    matrix = np.load(loc / "rbf.npy", mmap_mode="r")
    graph = load_npz(loc / "radius.npz")
    if m.startswith("radius_"):
        with np.load(base.history_path("geometry","probcover")) as order:
            first = order["local"][:100]
    else:
        first = np.load(loc / "cache/first.npy")
    eligible = np.load(ROOT / "inputs/eligible.npy")
    noise = plan["noises"][c]
    oracle = base.worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    chosen, observed = acquire(matrix, graph, loc/"cache", m, first, lambda ids: oracle.query(eligible[ids]))
    assert len(chosen) == len(np.unique(chosen)) == 2000
    np.testing.assert_array_equal(chosen[:100], first)
    audit = base.worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    np.testing.assert_array_equal(observed, audit.query(eligible[chosen]))
    base.worker.study.save_npz(path, local=chosen, rows=eligible[chosen], known=observed)


def collect():
    base.collect()
    with (ROOT/"accuracy.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(METHODS)*10*20
    assert len({(r["method"],r["condition"],r["budget"]) for r in rows}) == len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare","select","fit","collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    configure()
    if args.action == "prepare":
        prepare()
    elif args.action == "select":
        select(args.index)
    elif args.action == "fit":
        base.evaluate(args.index,"full")
    else:
        collect()
