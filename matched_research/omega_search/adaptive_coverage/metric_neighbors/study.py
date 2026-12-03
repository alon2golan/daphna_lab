"""Use the fixed BYOL selector and classifier while changing radius-neighbor identities."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

import native
import nearest
import support_run
from native import worker
from neighbors import nearest_other
from selector import Continuation
from weight import radius_graph, target_weights
from metric_local import transform


ROOT = Path(__file__).resolve().parent
METHODS = ("global_metric_support", "local_metric_support", "global_metric_probcover", "local_metric_probcover")
SCREEN = (400, 800, 1200, 1600, 2000)
DIGEST = worker.a.manifests.file_hash


def author_pc():
    file = support_run.PC / "run.py"
    spec = importlib.util.spec_from_file_location("original_pc", file)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    original, _ = pc.selectors()
    return pc, original


def first(method):
    if method.endswith("_probcover"):
        with np.load(support_run.PC / "verified.npz") as saved:
            return saved["local_indices"][:100]
    with np.load(native.STOCK / "uniform/after_0000.npz") as saved:
        return saved["local_indices"]


def geometry(metric):
    if DIGEST(ROOT/"metric_local.py") != "26905f77c39304926147b7af7b256bc720e00be8cb9eed79ce901339973399b0":
        raise ValueError("Different covariance transform from the prototype ablation")
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    z = worker.a.unit_features(arrays["train.features"][eligible])
    kernel = worker.similarity(plan)
    with np.load(support_run.PC/"edges.npz") as archive:
        graph = radius_graph(archive["edges"], len(z))
    degrees = graph.getnnz(axis=1)
    neighbors = None
    if metric == "local":
        neighbors = np.empty((len(z),13), dtype=np.int32)
        for start in range(0, len(z), 128):
            # Copy before excluding the diagonal of the immutable kernel.
            block = np.array(kernel[start:start+128], copy=True)
            for offset, row in enumerate(block):
                i = start+offset
                neighbors[i] = nearest_other(row, 13, i)
    transformed, _ = transform(z, np.empty((0,z.shape[1]), dtype=z.dtype), neighbors)
    v = worker.a.unit_features(transformed - z.mean(axis=0, dtype=np.float64))
    columns = np.empty(graph.nnz, dtype=np.int32)
    overlap = 0
    for start in range(0, len(v), 128):
        block = v[start:start+128] @ v.T
        for offset, row in enumerate(block):
            i = start+offset
            chosen = np.sort(np.r_[i, nearest_other(row, degrees[i]-1, i)])
            lo, hi = graph.indptr[i:i+2]
            columns[lo:hi] = chosen
            overlap += np.intersect1d(chosen,graph.indices[lo:hi],assume_unique=True).size
    transformed_graph = csr_matrix((np.ones(len(columns),dtype=np.int8),columns,graph.indptr.copy()),shape=graph.shape)
    np.testing.assert_array_equal(transformed_graph.getnnz(axis=1), degrees)
    np.testing.assert_array_equal(transformed_graph.diagonal(), np.ones(len(z)))
    path = ROOT/f"{metric}_graph.npz"
    save_npz(path, transformed_graph)
    worker.write(ROOT/f"{metric}_graph.json",dict(edges=transformed_graph.nnz, common_with_raw=int(overlap),
                 sha256=DIGEST(path), eligible_sha256=DIGEST(ROOT/"inputs/eligible.npy")))
    print(metric, len(z), transformed_graph.nnz, overlap, flush=True)


def acquire(method):
    metric = method.split("_")[0]
    plan = worker.checked_plan(ROOT)
    order = np.load(ROOT/"inputs/eligible.npy")
    location = ROOT/f"{metric}_graph.npz"
    identity = worker.source.read(ROOT/f"{metric}_graph.json")
    if DIGEST(location) != identity["sha256"] or DIGEST(ROOT/"inputs/eligible.npy") != identity["eligible_sha256"]:
        raise ValueError("Different acquisition graph")
    graph = load_npz(location)
    bought = first(method)
    if method.endswith("_probcover"):
        pc, original = author_pc()
        edges = graph.tocoo()
        coordinates = np.stack((edges.row, edges.col))
        # Prove the same call reproduces the archived next 100 under the original graph.
        with np.load(support_run.PC/"edges.npz") as raw, np.load(support_run.PC/"verified.npz") as old:
            replay = pc.query(original,None,raw["edges"],bought,np.ones(len(order)))
            np.testing.assert_array_equal(replay, old["local_indices"][100:200])
    else:
        state = Continuation(support_run.SPARSE/"cache")
    for budget in plan["budgets"][1:]:
        if method.endswith("_probcover"):
            new = pc.query(original,None,coordinates,bought,np.ones(len(order)))
        else:
            omega, _ = target_weights(graph, bought, np.zeros(len(bought),dtype=int), "uncovered_support")
            new, gains = state.query(omega)
            if budget == 200:
                dense, expected = worker.study.query(worker.similarity(plan),bought,omega)
                np.testing.assert_array_equal(new,dense)
                np.testing.assert_allclose(gains/(len(order)-len(bought)),expected,rtol=2e-12,atol=1e-15)
        bought = np.r_[bought,new]
        if len(np.unique(bought)) != budget:
            raise ValueError("Duplicate or missing purchases")
    worker.study.save_npz(support_run.history_file("geometry",method),local=bought,rows=order[bought],
                          known=np.array([],dtype=int))


def history(condition, method, eligible):
    with np.load(support_run.history_file(condition,method)) as selected:
        rows, ids = selected["rows"], selected["local"]
        np.testing.assert_array_equal(eligible[ids], rows)
        np.testing.assert_array_equal(ids[:100], first(method))
        if rows.shape != (2000,) or np.unique(rows).size != 2000 or selected["known"].size:
            raise ValueError("Invalid geometry-only trajectory")
        return rows, selected["known"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare","geometry","select","nn","screen","fit","collect"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    native.ROOT = support_run.ROOT = ROOT
    native.METHODS = METHODS
    support_run.BLIND = set(METHODS)
    support_run.history = history
    if args.stage == "prepare":
        support_run.prepare()
    elif args.stage == "geometry":
        geometry(("global","local")[args.index])
    elif args.stage == "select":
        acquire(METHODS[args.index])
    elif args.stage == "nn":
        plan = worker.checked_plan(ROOT)
        for i, ((method,_),_) in enumerate(nearest.histories(ROOT,plan)):
            nearest.replay(ROOT,plan,i,expected_first=first(method))
        nearest.collect(ROOT,plan)
    elif args.stage == "collect":
        support_run.collect()
    else:
        support_run.fit(args.index,SCREEN if args.stage=="screen" else None)
