"""Evaluate independent, full-pool orders through the archived native entry points."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "graph_variance_weight_20261211"
METHODS = ("agreement_max", "agreement_pc")


def load_evaluator():
    path = OLD / "evaluate.py"
    spec = importlib.util.spec_from_file_location("original_graph_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.METHODS = METHODS
    return module


def prepare(grid, bank):
    out = ROOT / bank
    manifest = json.loads((OLD / bank / "evaluation_manifest.json").read_text())
    audit = json.loads((out / "order_audit.json").read_text())
    assert audit["eligible_sha256"] == manifest["eligible_sha256"]
    for method in METHODS:
        with np.load(out / "orders" / (method + ".npz")) as src:
            assert audit["arms"][method]["order_sha256"] == hashlib.sha256(src["rows"].astype("<i8").tobytes()).hexdigest()
            assert audit["arms"][method]["unit_replay"] == 1400
    # archive() checks the full human vector and the bank's clean vector before slicing.
    grid.setup(bank, candidates=True)
    with (out / "candidate_nn.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 14 * len(METHODS) * len(grid.cases(bank))
    assert all(manifest["annotations"][r["condition"]][1] == r["annotation_sha256"]
               and int(r["test_count"]) == manifest["test_count"] for r in records)
    shutil.copyfile(OLD / bank / "evaluation_manifest.json", out / "evaluation_manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "fit", "full"))
    p.add_argument("bank", choices=("byol", "simclr", "imagenet50"))
    p.add_argument("index", nargs="?", type=int)
    args = p.parse_args()
    evaluator = load_evaluator()
    if args.stage == "prepare":
        prepare(evaluator, args.bank)
    else:
        tasks = [(m, c) for m in METHODS for c in evaluator.cases(args.bank)]
        method, case = tasks[args.index]
        evaluator.fit(args.bank, method, case, "screen" if args.stage == "fit" else "full")
