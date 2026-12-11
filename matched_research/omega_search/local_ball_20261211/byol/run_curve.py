"""Matched transformed-bootstrap scores with an audited linear replay before fitting."""
import argparse
import csv
from pathlib import Path

import numpy as np
import native
from native import worker
import run as support
from run_study import BUDGETS, DIGEST, archived_radius_graph
from uncertainty_curve import acquire_curve

ROOT = Path(__file__).resolve().parent
BASE = native.PROJECTS / "cifar100_covsplit_20261208/byol"
PC = native.PROJECTS / "cifar100_probcover_all_20261202"
REF = "radius_outer_bootstrap"
METHODS = (REF + "_exp", REF + "_log")


def history(c, m, eligible):
    with np.load(ROOT / "orders" / f"{c}_{m}.npz") as data:
        local, rows, known = data["local"], data["rows"], data["known"]
    np.testing.assert_array_equal(eligible[local], rows)
    if len(np.unique(local)) != BUDGETS[-1] or len(local) != len(known) or len(local) != BUDGETS[-1]:
        raise ValueError("Incomplete acquisition")
    return rows, known


def order(plan, c, shape, budget):
    pool = np.load(ROOT / "inputs/eligible.npy")
    noise = plan["noises"][c]
    oracle = worker.AcquiredOracle(noise["observed_path"], pool, noise["observed_sha256"])
    graph, edge_sha = archived_radius_graph(pool)
    matrix = worker.similarity(plan)
    with np.load(PC / "verified.npz") as gate:
        first = gate["local_indices"][:100]
    local, known = acquire_curve(matrix, graph, None, shape, first, lambda ids: oracle.query(pool[ids]), max_budget=budget)
    rows = pool[local]
    check = worker.AcquiredOracle(noise["observed_path"], pool, noise["observed_sha256"])
    np.testing.assert_array_equal(known, check.query(rows))
    return local, rows, known, edge_sha


def prepare():
    native.prepare()
    plan = worker.checked_plan(ROOT)
    plan.update(budgets=BUDGETS, requested_evaluations=len(BUDGETS)*len(plan["tasks"]))
    worker.write(ROOT / "plan.json", plan)
    matrix = worker.similarity(plan)
    proof = worker.source.read(Path(plan["geometry"]) / "geometry.json")
    kernel_sha = DIGEST(Path(matrix.filename))
    assert kernel_sha == proof["files"]["rbf"]["sha256"]
    local, rows, known, edge_sha = order(plan, "clean", "linear", 200)
    ref_path = BASE / "orders" / f"clean_{REF}.npz"
    with np.load(ref_path) as reference:
        for key, value in (("local",local),("rows",rows),("known",known)):
            np.testing.assert_array_equal(reference[key][:200], value)
    worker.write(ROOT / "linear_replay.json", dict(condition="clean", budget=200, exact_match=True,
        reference_order_sha256=DIGEST(ref_path), kernel_sha256=kernel_sha, radius_edges_sha256=edge_sha,
        annotation_sha256=plan["noises"]["clean"]["observed_sha256"]))
    (ROOT / "orders").mkdir(exist_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "select", "fit", "collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = support.ROOT = ROOT
    native.METHODS = METHODS
    support.BLIND = set()
    support.history = history
    if args.action == "prepare":
        prepare()
    elif args.action == "select":
        plan = worker.checked_plan(ROOT)
        t = plan["tasks"][args.index]
        c, m = t["condition"], t["method"]
        local, rows, known, _ = order(plan, c, m.split("_")[-1], BUDGETS[-1])
        worker.study.save_npz(ROOT/"orders"/f"{c}_{m}.npz", local=local, rows=rows, known=known)
    elif args.action == "fit":
        support.fit(args.index)
    else:
        support.collect()
        with (ROOT / "accuracy.csv").open() as stream:
            cells = {(r["condition"],r["method"],int(r["budget"])) for r in csv.DictReader(stream)}
        if cells != {(c,m,b) for c in native.CONDITIONS for m in METHODS for b in BUDGETS}:
            raise ValueError("Incomplete evaluation grid")
