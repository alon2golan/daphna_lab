"""Generate and certify full-pool, label-independent acquisition histories."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from selector import coordinates, direct_order, gaussian_order, normalized_graph, self_check, transformed, weights

PROJECT = Path("/cs/labs/daphna/tomn/projects")
ROOT = Path(__file__).resolve().parent
KERNEL_SHA = {
    "byol": "31f8c13336b52bd31cca6c21abf9dc4ecc39d13283243d4dc6581a8206fffb4f",
    "simclr": "aeb9b37305ee7f156c8b873f46237b7830b7fc21d2a99a539915645547692bea",
    "imagenet50": "db88b0df5597073d953f1d72a7375c11a4d3b63aa8bb613854d340f650593516",
}
BUDGET = 1400


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_source(relative, name, expected):
    path = PROJECT / relative
    if sha(path) != expected:
        raise ValueError(f"Archived helper changed: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_inputs(bank):
    geometry = load_source("covherding_balanced_coverage_20261211/geometry.py", "checked_geometry",
                           "d9956ac65417a784f8fd72c1ab57b4a5fe3670fc99bbe6d184737e1fa4e0fd57")
    verify = load_source("prototype_transfer_20261211/confirmation/verify.py", "checked_orders",
                         "c437a2e43688ef23fff8a3791eec5300115e6f8a9f946e4310fe993c376437a3")
    features, feature_hash, ids, ball_file, ball, classes = geometry.source(bank)
    eligible = np.load(ids)
    archive = (PROJECT / "imagenet50_covsplit_20261208" if bank == "imagenet50" else
               PROJECT / "cifar100_covsplit_20261208" / bank)
    kernel_dir = Path(json.loads((archive / "plan.json").read_text())["geometry"]) if bank == "byol" else archive / "geometry"
    kernel = kernel_dir / "rbf.npy"
    if sha(kernel) != KERNEL_SHA[bank]:
        raise ValueError("Full-pool Gaussian kernel differs from the comparison")
    np.testing.assert_array_equal(eligible, np.load(archive / "inputs/eligible.npy"))
    max_ref = verify.read_order(bank, archive, "clean", "maxherding", eligible)
    pc_ref = verify.read_order(bank, archive, "clean", "probcover", eligible)
    meta = dict(bank=bank, feature_sha256=feature_hash, eligible_sha256=sha(ids), ball_sha256=sha(ball_file),
                kernel_sha256=KERNEL_SHA[bank], classes=classes, n=len(eligible), radius=.65)
    return np.load(kernel, mmap_mode="r"), ball, eligible, max_ref, pc_ref, meta


def ball_orders(phi, graph, ref):
    pc = load_source("cifar100_probcover_all_20261202/run.py", "checked_probcover",
                     "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
    released, weighted = pc.selectors()
    edges = np.stack(graph.nonzero())
    control = np.empty(0, dtype=int)
    candidate = control.copy()
    unit = np.ones(len(phi))
    for start in range(0, BUDGET, 100):
        check = pc.query(released, None, edges, control, unit)
        np.testing.assert_array_equal(check, ref[start:start + 100])
        if start == 0:
            np.testing.assert_array_equal(check, pc.query(released, weighted, edges, control, unit))
        control = np.r_[control, check]
        score = weights(phi, transformed(phi, candidate))
        picked = pc.query(released, weighted, edges, candidate, score)
        candidate = np.r_[candidate, picked]
    return candidate


def save(bank, method, selected, eligible):
    selected = np.asarray(selected, dtype=np.int64)
    if len(selected) != BUDGET or len(np.unique(selected)) != BUDGET or selected.min() < 0 or selected.max() >= len(eligible):
        raise ValueError(f"Malformed {method} selection on {bank}")
    dest = ROOT / bank / "orders" / (method + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, local=selected, rows=eligible[selected])
    tmp.replace(dest)
    return hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()


def run(bank):
    self_check()
    kernel, balls, eligible, max_ref, pc_ref, meta = raw_inputs(bank)
    root = ROOT / bank
    root.mkdir(exist_ok=True)
    if kernel.shape != balls.shape or kernel.shape != (len(eligible), len(eligible)):
        raise ValueError("Raw target and neighborhood dimensions differ")
    print("Building eligible-only 50-neighbor graph", bank, flush=True)
    graph = normalized_graph(kernel)
    phi, diagnostics = coordinates(graph, meta["classes"])
    print("Certified graph eigenspace", diagnostics, flush=True)
    audit = dict(meta, eigenspace=diagnostics, undirected_graph_entries=int(graph.nnz), orders={},
                 pc_reference_replay=BUDGET, max_reference_replay=BUDGET)
    for method, select in (("spectral_pc", lambda: ball_orders(phi, balls, pc_ref)),
                           ("spectral_direct", lambda: direct_order(phi, BUDGET)),
                           ("spectral_max", lambda: gaussian_order(kernel, phi, BUDGET, max_ref))):
        order = select()
        audit["orders"][method] = dict(sha256=save(bank, method, order, eligible),
            max_overlap_100=len(np.intersect1d(order[:100], max_ref[:100])),
            probcover_overlap_100=len(np.intersect1d(order[:100], pc_ref[:100])))
        print("Saved", bank, method, len(order), flush=True)
    (root / "order_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", choices=KERNEL_SHA)
    run(ap.parse_args().bank)
