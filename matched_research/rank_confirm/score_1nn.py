"""Score exhaustive cosine 1NN on the exact label sets used in the fresh graph runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import run_official as npc


SEEDS = (74, 75, 76)
FEATURE_KEYS = ("train_features", "test_features", "test_targets")
GRAPH_SHA = "b76897f7fb38c60d56a9865ca7b3acd8aba7d7aa4af0e9eb4e336b29fda7b892"


def unit(features):
    features = features.astype(np.float64)
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Invalid feature norms")
    return features / norm


def score(inputs, graph, output):
    if (output / "pairs.csv").exists():
        raise FileExistsError(output / "pairs.csv")
    paths = {name: inputs / f"{name}.npy" for name in FEATURE_KEYS}
    for name, path in paths.items():
        if npc.file_sha256(path) != npc.BANK_HASHES[name]:
            raise ValueError(f"The verified BYOL bank changed at {path}")
    train = unit(np.load(paths["train_features"], allow_pickle=False))
    test = unit(np.load(paths["test_features"], allow_pickle=False))
    truth = np.load(paths["test_targets"], allow_pickle=False)
    if train.shape != (50000, 512) or test.shape != (10000, 512) or truth.shape != (10000,):
        raise ValueError("Unexpected CIFAR-100 feature or label shapes")
    rows, graph_proofs = [], {}
    for seed in SEEDS:
        for condition in npc.CONDITIONS:
            case = f"{condition}_s{seed}"
            graph_record = graph / "results" / f"{case}.json"
            graph_proofs[case] = npc.file_sha256(graph_record)
            proof = json.loads(graph_record.read_text())
            if ((proof["seed"], proof["condition"], proof["test_count"]) != (seed, condition, len(test))
                    or proof["graph_sha256"] != GRAPH_SHA
                    or tuple(row["budget"] for row in proof["rows"]) != npc.BUDGETS):
                raise ValueError(f"Unexpected matched graph results for {case}")
            fits = graph / "runs" / case / "fits"
            with np.load(fits / "02000" / "fit_inputs.npz", allow_pickle=False) as last:
                anchors = last["acquired_indices"]
            if len(anchors) != 2000 or len(np.unique(anchors)) != len(anchors) or np.any((anchors < 0) | (anchors >= len(train))):
                raise ValueError(f"Invalid acquisition order for {case}")
            cosine = test @ train[anchors].T
            for episode in proof["rows"]:
                budget = episode["budget"]
                snapshot = fits / f"{budget:05d}" / "fit_inputs.npz"
                snapshot_hash = npc.file_sha256(snapshot)
                if snapshot_hash != episode["input_sha256"]:
                    raise ValueError(f"The retained-label snapshot differs from the graph run at {snapshot}")
                with np.load(snapshot, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["acquired_indices"], anchors[:budget])
                    keep, observed = saved["base_keep"], saved["observed_labels"]
                if (keep.dtype != np.bool_ or keep.shape != (budget,) or observed.shape != (budget,)
                        or int(keep.sum()) != episode["retained"] or not keep.any()):
                    raise ValueError(f"Invalid kept labels at {snapshot}")
                # argmax breaks exact cosine ties by the first kept acquisition position.
                nearest = cosine[:, :budget][:, keep].argmax(axis=1)
                predictions = observed[keep][nearest].astype("<i8")
                correct = int((predictions == truth).sum())
                rows.append(dict(condition=condition, budget=budget, seed=seed, retained=int(keep.sum()),
                                 official_pct=episode["official"] / 100, raw_pct=episode["raw6"] / 100,
                                 rank_pct=episode["rank6"] / 100, nn_pct=100 * correct / len(truth),
                                 nn_correct=correct, test_count=len(truth), input_sha256=snapshot_hash,
                                 prediction_sha256=npc.array_sha256(predictions)))
            print(f"Scored all five budgets for {case}", flush=True)
    with (output / "pairs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    npc.write_json(output / "provenance.json", dict(
        scorer_sha256=npc.file_sha256(Path(__file__)), inputs={name: npc.BANK_HASHES[name] for name in paths},
        archived_graph=str(graph), graph_proofs=graph_proofs, test_count=len(truth), pairs=len(rows),
        similarity="float64 cosine, exact full scan of the original AUM keep set",
        tie_break="first retained image in acquisition order"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "graph", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.inputs, args.graph, args.output)
