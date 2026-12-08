"""Run fixed-pool BYOL experiments with the archived classifier and annotation protocol."""
import argparse
from pathlib import Path
import sys
import os

import numpy as np
import native
from native import worker
import run as support
from weight import radius_graph
from split_rules import METHODS, LITERAL_METHODS, acquire

ROOT = Path(os.environ.get("COV_STUDY_ROOT", Path(__file__).resolve().parent))
if ROOT.name == "byol_literal":
    METHODS = LITERAL_METHODS
PC = native.PROJECTS / "cifar100_probcover_all_20261202"
CACHE = native.PROJECTS / "cifar100_broadcast_margin_20261129/sparse/cache"


def history(c, m, eligible):
    with np.load(ROOT/"orders"/f"{c}_{m}.npz") as data:
        selected, rows, observed = data["local"], data["rows"], data["known"]
    np.testing.assert_array_equal(eligible[selected], rows)
    if len(np.unique(selected)) != 2000:
        raise ValueError("Invalid history")
    return rows, observed


def configure():
    native.ROOT = support.ROOT = ROOT
    native.METHODS = METHODS
    support.BLIND = set()
    support.history = history


def prepare():
    configure()
    native.prepare()
    plan = worker.checked_plan(ROOT)
    pool = np.load(ROOT/"inputs/eligible.npy")
    np.testing.assert_array_equal(pool, np.load(PC.parent/"cifar100_published_controls_45k_20261129/inputs/global_rows.npy"))
    with np.load(PC/"verified.npz") as gate:
        if worker.a.manifests.file_hash(PC/"edges.npz") != str(gate["edge_sha"]):
            raise ValueError("Changed radius geometry")
    if worker.source.read(CACHE/"cache.json")["rbf_sha256"] != worker.source.read(Path(plan["geometry"])/"geometry.json")["files"]["rbf"]["sha256"]:
        raise ValueError("Wrong kernel cache")
    (ROOT/"orders").mkdir(exist_ok=True)


def select(i):
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][i]
    c, m = task["condition"], task["method"]
    pool = np.load(ROOT/"inputs/eligible.npy")
    noise = plan["noises"][c]
    oracle = worker.AcquiredOracle(noise["observed_path"], pool, noise["observed_sha256"])
    with np.load(PC/"edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(pool))
    if m.startswith("radius_"):
        with np.load(PC/"verified.npz") as gate:
            first = gate["local_indices"][:100]
    else:
        first = np.load(CACHE/"first.npy")
    selected, known = acquire(worker.similarity(plan), graph, CACHE, m, first, lambda ix: oracle.query(pool[ix]))
    audit_oracle = worker.AcquiredOracle(noise["observed_path"], pool, noise["observed_sha256"])
    np.testing.assert_array_equal(known, audit_oracle.query(pool[selected]))
    worker.study.save_npz(ROOT/"orders"/f"{c}_{m}.npz", local=selected, rows=pool[selected], known=known)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "select", "fit", "collect"))
    cli.add_argument("i", type=int, nargs="?")
    args = cli.parse_args()
    configure()
    if args.action == "prepare":
        prepare()
    elif args.action == "select":
        select(args.i)
    elif args.action == "fit":
        support.fit(args.i)
    else:
        support.collect()
        import csv
        with (ROOT/"accuracy.csv").open() as stream:
            if len(list(csv.DictReader(stream))) != len(METHODS) * len(native.CONDITIONS) * 20:
                sys.exit("Expected every planned condition and budget")
