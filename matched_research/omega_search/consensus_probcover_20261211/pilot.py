"""Use the published ProbCover choice at a frozen radius with one-sided consensus targets."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
BAL = P / "covherding_balanced_coverage_20261211"
METHOD = "pc_consensus_target"


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def order(bank):
    import torch
    from scipy import sparse
    from geometry import sha
    from select_order import selectors
    from select_targets import nearest_other, targets, unit

    root = ROOT / bank
    base = BAL / bank
    meta = json.loads((base / "geometry.json").read_text())
    src = P / "imagenet50_covsplit_20261208" if bank == "imagenet50" else P / "cifar100_covsplit_20261208" / bank
    geo = Path(json.loads((src / "plan.json").read_text())["geometry"]) if bank == "byol" else src / "geometry"
    kernel_file = geo / "rbf.npy"
    common = module_at("native_backup_study", P / "covherding_two_representative_20261211/study.py")
    for path, expected in [(Path(meta["features_path"]), meta["feature_sha256"]),
                           (src / "inputs/eligible.npy", meta["eligible_sha256"]),
                           (base / "graph.npz", meta["graph_sha256"]), (kernel_file, common.KERNEL_SHA[bank])]:
        if sha(path) != expected:
            raise ValueError(f"Source hash changed: {path}")
    eligible = np.load(src / "inputs/eligible.npy")
    x = unit(np.ascontiguousarray(np.load(meta["features_path"], mmap_mode="r")[eligible]))
    near = nearest_other(np.load(kernel_file, mmap_mode="r"))
    t = targets(x, near)
    radius = meta["radius"]
    if radius != (.65 if bank == "imagenet50" else .50):
        raise ValueError("Changed calibrated radius")
    z = torch.from_numpy(x)
    smooth = torch.from_numpy(t)
    blocks = []
    missing_self = 0
    for lo in range(0, len(z), 128):
        within = (torch.cdist(z[lo:lo+128], smooth) < radius).numpy()
        i = np.arange(len(within))
        missing_self += int((~within[i, lo+i]).sum())
        within[i, lo+i] = True
        blocks.append(sparse.csr_matrix(within))
    graph = sparse.vstack(blocks, format="csr")
    pc, published, _ = selectors()
    raw_graph = sparse.load_npz(base / "graph.npz").tocoo()
    raw_edges = np.stack((raw_graph.row, raw_graph.col))
    with np.load(base / "orders/pc_calibrated.npz") as ref:
        expected = ref["local"]
        np.testing.assert_array_equal(eligible[expected], ref["rows"])
    weights = np.ones(len(x))
    def acquire(edges, reference=None):
        selected = np.empty(0, dtype=int)
        for budget in range(100, 1401, 100):
            selected = np.r_[selected, pc.query(published, None, edges, selected, weights)]
            if reference is not None:
                np.testing.assert_array_equal(selected, reference[:budget])
        return selected
    acquire(raw_edges, expected)
    coo = graph.tocoo()
    picks = acquire(np.stack((coo.row, coo.col)))
    dest = root / "orders" / (METHOD + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pc.save_npz(dest, local=picks, rows=eligible[picks])
    audit = dict(bank=bank, features_sha256=meta["feature_sha256"], eligible_sha256=meta["eligible_sha256"],
                 radius=radius, direct_reference_replay=1400, original_edges=raw_graph.nnz, consensus_edges=graph.nnz,
                 added_self_edges=missing_self, order_sha256=sha(dest), first100_overlap=int(np.isin(picks[:100], expected[:100]).sum()))
    (root / "order_audit.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)


def nearest(bank):
    from exploratory_nn import neighbors
    import evaluation as native
    from geometry import sha

    src = native.ARCHIVE[bank]
    base = BAL / bank
    if bank == "imagenet50":
        source = src / "inputs/bank"
        files = [source / name for name in ("train_features.npy", "test_features.npy", "test_targets.npy")]
    else:
        meta = json.loads((src / "inputs/provenance.json").read_text())["files"]
        np.testing.assert_array_equal(np.load(meta["train.labels"]), np.load(native.HUMAN / "clean.npy"))
        files = [meta[name] for name in ("train.features", "test.features", "test.labels")]
    x, test, truth = [np.load(f, mmap_mode="r") for f in files]
    root = ROOT / bank
    rows = []
    for method, folder in [(METHOD, root), ("pc_calibrated", base)]:
        with np.load(folder / "orders" / (method + ".npz")) as handle:
            ids = handle["rows"]
        gallery = neighbors(x, test, ids)
        cases = ["clean", "sym20", "sym30", "sym40", "sym50"]
        if bank != "imagenet50":
            cases.append("cifar100n")
        for case in cases:
            if bank == "imagenet50":
                path = src / "inputs" / (case + ".npy")
                expected = json.loads((src / "inputs/annotation_hashes.json").read_text())[case]
            else:
                noise = json.loads((src / "plan.json").read_text())["noises"][case]
                path, expected = Path(noise["observed_path"]), noise["observed_sha256"]
                if case == "cifar100n" and expected != native.HUMAN_HASH:
                    raise ValueError("Unverified human annotation vector")
            if sha(path) != expected:
                raise ValueError("Annotation vector mismatch")
            hit = np.count_nonzero(np.load(path)[gallery] == truth, axis=1)
            for budget, correct in zip(range(100, 1401, 100), hit):
                rows.append(dict(bank=bank, method=method, condition=case, budget=budget, seed=0, annotation_sha256=expected,
                                 correct=int(correct), test_count=len(truth), one_nn=100*correct/len(truth)))
    native.save_csv(root / "nearest.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=["byol", "simclr", "imagenet50"])
    parser.add_argument("stage", choices=["order", "nearest", "prepare", "fit", "export"])
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.stage == "order":
        order(args.bank)
    elif args.stage == "nearest":
        nearest(args.bank)
    else:
        pilot = module_at("native_backup_study", P / "covherding_two_representative_20261211/study.py")
        pilot.METHOD, pilot.ROOT = METHOD, ROOT
        pilot.evaluate(args.bank, args.stage, args.index)
