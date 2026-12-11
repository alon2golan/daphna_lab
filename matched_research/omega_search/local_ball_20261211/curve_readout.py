"""Score existing uncertainty-curve orders by cosine 1NN without any classifier fits."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/cs/labs/daphna/tomn/projects")
CONTROL = "radius_outer_bootstrap"
BANKS = ("byol", "simclr", "barlow", "moco", "imagenet50")
BUDGETS = np.arange(100, 1401, 100)


def paths(bank, condition, shape):
    method = CONTROL if shape == "linear" else f"{CONTROL}_{shape}"
    if bank == "byol":
        root = "cifar100_covsplit_20261208" if shape == "linear" else "covherding_uncertainty_curve_20261211"
        return PROJECT / root / bank / "orders" / f"{condition}_{method}.npz"
    if bank == "imagenet50":
        root = "imagenet50_covsplit_20261208" if shape == "linear" else f"imagenet50_{method}_20261211"
        return PROJECT / root / "orders" / condition / f"{method}.npz"
    root = PROJECT / "cifar100_covsplit_20261208" if shape == "linear" else PROJECT / f"cifar100_{method}_20261211/transfer"
    return root / bank / "orders" / condition / f"{method}.npz"


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return x / norms


def readout(bank):
    if bank == "imagenet50":
        root = PROJECT / "imagenet50_covsplit_20261208"
        data = root / "inputs/bank"
        files = [data / f"{s}_features.npy" for s in ("train", "test")] + [data / "test_targets.npy"]
        digests = json.loads((root / "inputs/annotation_hashes.json").read_text())
        labels = {c: root / f"inputs/{c}.npy" for c in digests}
    else:
        root = PROJECT / "cifar100_covsplit_20261208" / bank
        manifest = json.loads((root / "inputs/provenance.json").read_text())["files"]
        files = [manifest[k] for k in ("train.features", "test.features", "test.labels")]
        noise = json.loads((root / "plan.json").read_text())["noises"]
        digests = {c: info["observed_sha256"] for c, info in noise.items()}
        labels = {c: Path(info["observed_path"]) for c, info in noise.items()}
        human = PROJECT / "cifar100n_expansion_20261129/inputs"
        np.testing.assert_array_equal(np.load(manifest["train.labels"]), np.load(human / "clean.npy"))
        assert digests["cifar100n"] == hashlib.sha256((human / "human.npy").read_bytes()).hexdigest()
    train, test, truth = (np.load(path, mmap_mode="r") for path in files)
    eligible = np.load(root / "inputs/eligible.npy")
    histories = {}
    for c, path in labels.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digests[c]
        observed = np.load(path)
        for shape in ("linear", "exp", "log"):
            with np.load(paths(bank, c, shape)) as order:
                ids, y = order["rows"][:1400], order["known"][:1400]
                np.testing.assert_array_equal(ids, eligible[order["local"][:1400]])
                np.testing.assert_array_equal(y, observed[ids])
                assert len(ids) == len(np.unique(ids)) == 1400
                histories[c, shape] = ids, y
                np.testing.assert_array_equal(ids[:100], histories[c, "linear"][0][:100])
    correct = nearest_counts(train, test, truth, histories)
    for (c, shape), counts in correct.items():
        ids = histories[c, shape][0]
        base = histories[c, "linear"][0]
        for b, count in zip(BUDGETS, counts):
            yield (bank, c, shape, b, len(np.setdiff1d(ids[:b], base[:b])),
                   digests[c], count, len(test), 100.0 * count / len(test))


def nearest_counts(train, test, truth, histories):
    # Reuse the dot product of a test item with a selected center across conditions.
    centers = np.unique(np.concatenate([ids for ids, _ in histories.values()]))
    x = unit(train[centers])
    indices = {key: np.searchsorted(centers, ids) for key, (ids, _) in histories.items()}
    correct = {key: np.zeros(len(BUDGETS), dtype=int) for key in histories}
    for start in range(0, len(test), 512):
        actual = truth[start:start + 512]
        similarity = x @ unit(test[start:start + 512]).T
        columns = np.arange(len(actual))
        for key, order in indices.items():
            y = histories[key][1]
            best = np.full(len(actual), -np.inf, dtype=similarity.dtype)
            prediction = np.empty_like(actual)
            for step, b in enumerate(BUDGETS):
                block = similarity[order[b-100:b]]
                row = block.argmax(axis=0)
                score = block[row, columns]
                better = score > best
                prediction[better] = y[b-100 + row[better]]
                best[better] = score[better]
                correct[key][step] += np.count_nonzero(prediction == actual)
    return correct


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=BANKS)
    stream = csv.writer(sys.stdout, lineterminator="\n")
    stream.writerow(["bank", "condition", "shape", "budget", "changed_images",
                     "annotation_sha256", "correct", "test_count", "one_nn"])
    stream.writerows(readout(cli.parse_args().bank))
