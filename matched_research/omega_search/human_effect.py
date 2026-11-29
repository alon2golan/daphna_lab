"""Paired test-image uncertainty and a post-acquisition decomposition on CIFAR-100N."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from export import HUMAN, MARGINS, STOCK, folder


BUDGETS = (400, 800, 1200, 1600, 2000)
METHODS = ("risk_only", "bootstrap", "maxherding", "js", "uherding")


def bundle(output):
    pool = np.load(STOCK / "inputs/eligible.npy")
    first = np.load(MARGINS / "sparse/cache/first.npy")
    raw = np.load(HUMAN / "inputs/human.npy")
    histories = {}
    for method in METHODS:
        if method in ("risk_only", "bootstrap"):
            ids = first.copy()
            root = MARGINS / "sparse/results" / f"cifar100n_{method}"
            for budget in range(200, 2001, 100):
                with np.load(root / f"query_{budget:04d}.npz") as record:
                    np.testing.assert_array_equal(record["previous"], ids)
                    chosen = record["chosen"]
                    np.testing.assert_array_equal(record["annotations"], raw[pool[chosen]])
                    ids = np.r_[ids, chosen]
            selected = pool[ids]
            with (root / "metrics.csv").open() as handle:
                scores = {int(r["budget"]):float(r["one_nn"]) for r in csv.DictReader(handle)}
        else:
            root = folder("cifar100n", method)
            selected = np.load(root / "selected_indices.npy")
            np.testing.assert_array_equal(np.load(root / "observed_annotations.npy"), raw[selected])
            scores = {b: json.loads((root / f"budget_{b:04d}/metrics.json").read_text())["accuracy_1nn_percent"] for b in BUDGETS}
        if len(selected) != len(np.unique(selected)) or not len(selected) == 2000:
            raise ValueError("Invalid acquisition")
        np.testing.assert_array_equal(selected[:100], pool[first])
        histories[method] = selected
        histories[method + "_accuracy"] = [scores[b] for b in BUDGETS]
    np.savez_compressed(output, **histories)


def write_rows(output, rows):
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(history, bank, labels, output):
    pin = json.loads((Path(__file__).resolve().parents[1] / "human_grid/annotation_manifest.json").read_text())
    for key in ("clean", "human"):
        if hashlib.sha256((labels / f"{key}.npy").read_bytes()).hexdigest() != pin[f"{key}_sha256"]:
            raise ValueError("CIFAR-100N input hash changed")
    clean = np.load(bank / "train_targets.npy")
    np.testing.assert_array_equal(clean, np.load(labels / "clean.npy"))
    human = np.load(labels / "human.npy")
    train, test = (np.load(bank / f"{s}_features.npy") for s in ("train", "test"))
    for z in (train, test):
        z /= np.linalg.norm(z, axis=1, keepdims=True)
    truth = np.load(bank / "test_targets.npy")
    details, intervals, correct = [], [], {}
    with np.load(history) as history_file:
        for method in METHODS:
            acquired = history_file[method]
            similarity = test @ train[acquired].T
            for t, budget in enumerate(BUDGETS):
                used = acquired[:budget]
                nearest = used[similarity[:, :budget].argmax(axis=1)]
                hits = human[nearest] == truth
                acc = 100 * hits.mean()
                if abs(acc - history_file[method + "_accuracy"][t]) > .021:
                    raise ValueError(f"1NN failed to reproduce native accuracy at {method}/{budget}")
                clean_anchor = 100 * np.mean(clean[nearest] == truth)
                details.append(dict(method=method, budget=budget, one_nn=acc, clean_anchor_diagnostic=clean_anchor,
                                    annotation_effect=acc-clean_anchor, acquired_mislabel_percent=100*np.mean(human[used]!=clean[used]),
                                    test_with_mislabeled_anchor_percent=100*np.mean(human[nearest]!=clean[nearest])))
                correct[method, budget] = hits.astype(float)
    for ref in METHODS[1:]:
        paired = np.stack([correct["risk_only", b] - correct[ref, b] for b in BUDGETS]).mean(axis=0)
        # Keep CIFAR-100's fixed class balance. Each image carries all five checkpoints.
        rng = np.random.default_rng(20261129)
        replicates = np.zeros(5000)
        for cls in np.unique(truth):
            values = paired[truth == cls]
            replicates += values[rng.integers(len(values), size=(len(replicates), len(values)))].sum(axis=1)
        replicates /= len(truth)
        low, high = 100*np.quantile(replicates, [.025, .975])
        intervals.append(dict(reference=ref, gain_pp=100*paired.mean(), lower95=low, upper95=high,
                              test_images=len(truth), resamples=len(replicates)))
    write_rows(output / "human_effect.csv", details)
    write_rows(output / "human_paired_ci.csv", intervals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("bundle").add_argument("output", type=Path)
    s = sub.add_parser("score")
    for name in ("history", "bank", "labels", "output"):
        s.add_argument(name, type=Path)
    args = p.parse_args()
    if args.action == "bundle":
        bundle(args.output)
    else:
        score(args.history, args.bank, args.labels, args.output)
