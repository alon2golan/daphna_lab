"""Run paired, train-pool-only NPC readout experiments on saved released episodes."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "netta"))
import run_official as npc


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid feature norm")
    return x / norms


def recenter(train, centers, labels, block=2048):
    sums = np.zeros_like(centers, dtype=np.float64)
    weighted = np.zeros_like(sums)
    for start in range(0, len(train), block):
        points = train[start:start + block]
        similarity = points @ centers.T
        owner = similarity.argmax(1)
        best = similarity[np.arange(len(points)), owner]
        similarity[labels[None, :] == labels[owner, None]] = -np.inf
        rival = similarity.max(1)
        margin = np.where(np.isfinite(rival), best - rival, 1.)
        order = np.argsort(owner, kind="stable")
        keys, starts = np.unique(owner[order], return_index=True)
        points = points[order]
        sums[keys] += np.add.reduceat(points, starts, axis=0, dtype=np.float64)
        weighted[keys] += np.add.reduceat(points * margin[order, None], starts, axis=0, dtype=np.float64)
    for table in (sums, weighted):
        empty = np.linalg.norm(table, axis=1) == 0
        table[empty] = centers[empty]
    return unit(sums).astype(centers.dtype), unit(weighted).astype(centers.dtype)


def classify(test, centers, labels):
    return np.concatenate([labels[(block @ centers.T).argmax(1)] for block in np.array_split(test, 5)])


def graph_prediction(walk, project, retained, labels):
    evidence = np.zeros((walk.shape[0], 100), dtype=np.float32)
    evidence[retained, labels] = 1
    def propagate(matrix, scores):
        if isinstance(matrix, np.ndarray):
            return np.concatenate([scores[block].sum(axis=1) for block in np.array_split(matrix, 32)])
        return matrix @ scores
    for _ in range(5):
        evidence = propagate(walk, evidence)
    return propagate(project, evidence).argmax(1)


def load_graph(path):
    try:
        from scipy.sparse import csr_matrix
    except ImportError:
        csr_matrix = None
    if npc.file_sha256(path) != "b76897f7fb38c60d56a9865ca7b3acd8aba7d7aa4af0e9eb4e336b29fda7b892":
        raise ValueError("Wrong archived geometry")
    def matrix(nbr):
        if csr_matrix is None:
            return nbr
        n, k = nbr.shape
        return csr_matrix((np.ones(n*k, np.float32), nbr.ravel(), np.arange(0, n*k+1, k)), shape=(n, 50000))
    with np.load(path, allow_pickle=False) as data:
        return matrix(data["neighbors"]), matrix(data["heldout"])


def verified_fit(run, base):
    path = run / "fits" / f"{base['budget']:05d}" / "fit_inputs.npz"
    if npc.file_sha256(path) != base["fit_inputs_sha256"]:
        raise ValueError(f"Snapshot checksum differs at {path}")
    with np.load(path, allow_pickle=False) as fit:
        order, labels, keep = (fit[key] for key in ("acquired_indices", "observed_labels", "base_keep"))
    if (keep.dtype != np.bool_ or len(order) != base["budget"] or keep.sum() != base["kept"]
            or len(np.unique(order)) != len(order) or np.any((order < 0) | (order >= 50000))
            or labels.shape != keep.shape or np.any((labels < 0) | (labels >= 100))):
        raise ValueError("Invalid released fit")
    return order[keep], labels[keep]


def run_case(args):
    bank = {}
    for name in ("train_features", "test_features", "test_targets"):
        path = args.inputs / (name + ".npy")
        if npc.file_sha256(path) != npc.BANK_HASHES[name]:
            raise ValueError(f"Input mismatch at {path}")
        bank[name] = np.load(path, allow_pickle=False)
    train, test = (unit(bank[key]) for key in ("train_features", "test_features"))
    truth = bank["test_targets"]
    graph = load_graph(args.graph) if args.graph else None
    if args.graph:
        import prototypes
        with np.load(args.graph, allow_pickle=False) as source:
            banks = prototypes.feature_banks(bank["train_features"], bank["test_features"], source["neighbors"])
    result = []
    for seed in args.seeds:
        for condition in args.conditions:
            run = args.runs / f"{condition}_s{seed}"
            summary = json.loads((run / "summary.json").read_text())
            prov = json.loads((run / "provenance.json").read_text())
            if ((summary["condition"], summary["seed"], summary["smoke"]) != (condition, seed, False)
                    or prov["upstream_source_sha256"] != npc.UPSTREAM_SOURCE_SHA256
                    or prov["input_manifest"]["bank_sha256"] != npc.BANK_HASHES
                    or tuple(r["budget"] for r in summary["cells"]) != npc.BUDGETS):
                raise ValueError(f"Unexpected reference trajectory {run}")
            for base in summary["cells"]:
                ids, labels = verified_fit(run, base)
                centers = train[ids]
                plain, weighted = recenter(train, centers, labels)
                predictions = {name: classify(test, values, labels) for name, values in
                               (("nn", centers), ("lloyd", plain), ("margin", weighted))}
                if graph is not None:
                    predictions["raw6"] = graph_prediction(*graph, ids, labels)
                    for name, (support, heldout) in banks.items():
                        predictions["proto_"+name] = prototypes.predict(support, heldout, ids, labels,
                                                                        euclidean=name == "simple")
                row = dict(condition=condition, seed=seed, budget=base["budget"], retained=len(ids),
                           fit_sha=base["fit_inputs_sha256"], npc_pct=base["accuracy"])
                for name, pred in predictions.items():
                    row[name + "_pct"] = 100 * int((pred == truth).sum()) / len(truth)
                    row[name + "_sha"] = npc.array_sha256(pred.astype("<i8"))
                result.append(row)
            print(f"Scored {condition} seed {seed}", flush=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for positional in ("runs", "inputs", "output"):
        parser.add_argument(positional, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", choices=npc.CONDITIONS, default=npc.CONDITIONS)
    parser.add_argument("--graph", type=Path)
    run_case(parser.parse_args())
