"""A single label-independent BYOL acquisition order scored under ten native conditions."""
import argparse
import csv
import importlib
from pathlib import Path

import numpy as np

import native
from native import worker
import run as support

ROOT = Path(__file__).resolve().parent
METHOD_FILE = ROOT / "method.txt"
METHOD = METHOD_FILE.read_text().strip() if METHOD_FILE.exists() else "local_ball"
if METHOD not in ("local_ball", "density_vote"):
    raise ValueError(f"Unrecognized BYOL method {METHOD!r}")
BUDGETS = list(range(100, 1401, 100))
ORDER = ROOT / "order.npz"
DIGEST = worker.a.manifests.file_hash


def history(condition, method, eligible):
    assert method == METHOD
    proof = worker.source.read(ROOT / "order_identity.json")
    if DIGEST(ORDER) != proof["order_sha256"] or DIGEST(ROOT / "inputs/eligible.npy") != proof["eligible_sha256"]:
        raise ValueError("Acquisition order or pool changed")
    with np.load(ORDER) as data:
        local, rows = data["local"], data["rows"]
    np.testing.assert_array_equal(eligible[local], rows)
    if len(local) != BUDGETS[-1] or len(np.unique(local)) != len(local):
        raise ValueError("Order is incomplete or has duplicates")
    return rows, None


def archived_radius_graph(eligible):
    from weight import radius_graph

    baseline = native.PROJECTS / "cifar100_probcover_all_20261202"
    reference_pool = native.PROJECTS / "cifar100_published_controls_45k_20261129/inputs/global_rows.npy"
    np.testing.assert_array_equal(eligible, np.load(reference_pool))
    edge_file = baseline / "edges.npz"
    edge_sha = DIGEST(edge_file)
    with np.load(baseline / "verified.npz") as gate:
        if edge_sha != str(gate["edge_sha"]):
            raise ValueError("Archived ProbCover edges changed")
    with np.load(edge_file) as data:
        graph = radius_graph(data["edges"], len(eligible))
    return graph, edge_sha


def select():
    selector = importlib.import_module(METHOD)

    native.prepare()
    plan = worker.checked_plan(ROOT)
    plan.update(budgets=BUDGETS, requested_evaluations=len(BUDGETS)*len(plan["tasks"]))
    worker.write(ROOT / "plan.json", plan)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    matrix = worker.similarity(plan)
    if matrix.shape != (len(eligible), len(eligible)):
        raise ValueError("Geometry does not cover the matched pool")
    kernel_sha = DIGEST(Path(matrix.filename))
    geometry = worker.source.read(Path(plan["geometry"]) / "geometry.json")
    if kernel_sha != geometry["files"]["rbf"]["sha256"]:
        raise ValueError("Gaussian kernel checksum differs from the published run")
    selector_inputs = {}
    geometry_proof = {}
    if METHOD == "density_vote":
        selector_inputs["graph"], geometry_proof["radius_edges_sha256"] = archived_radius_graph(eligible)
    local = np.asarray(selector.select_order(matrix, **selector_inputs, batch_size=100, max_budget=BUDGETS[-1]))
    if local.shape != (BUDGETS[-1],) or local.dtype.kind not in "iu" or local.min() < 0 or local.max() >= len(eligible):
        raise ValueError("Invalid full-pool acquisition indices")
    if len(np.unique(local)) != len(local):
        raise ValueError("Repeated acquisition")
    worker.study.save_npz(ORDER, local=local, rows=eligible[local])
    worker.write(ROOT / "order_identity.json", dict(
        eligible_sha256=DIGEST(ROOT / "inputs/eligible.npy"), order_sha256=DIGEST(ORDER),
        selector_sha256=DIGEST(Path(selector.__file__)), kernel_sha256=kernel_sha, **geometry_proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "fit", "collect"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    native.ROOT = support.ROOT = ROOT
    native.METHODS = (METHOD,)
    support.BLIND = {METHOD}
    support.history = history
    if args.action == "select":
        select()
    elif args.action == "fit":
        support.fit(args.index)
    else:
        support.collect()
        with (ROOT / "accuracy.csv").open() as stream:
            observed = {(r["condition"], int(r["budget"])) for r in csv.DictReader(stream)}
        if observed != {(c,b) for c in native.CONDITIONS for b in BUDGETS}:
            raise ValueError("Incomplete evaluation grid")
