"""Paired correction-gain and bootstrap coverage runs on seeded 5,000-row slices."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "weights"))
from pilot import NATIVE_GEOMETRY, load_inputs
from weights import rank_probabilities, target_weights

SEEDS = (20261129, 20261130, 20261201)


def gain_weights(similarity, acquired, observations):
    probabilities = rank_probabilities(len(acquired))
    # Each column is one target. Stable rank order matches the bootstrap control.
    anchor_sim = similarity[acquired]
    nclass = int(observations.max()) + 1
    omega = np.empty(similarity.shape[0])
    for start in range(0, len(omega), 256):
        group = slice(start, start + 256)
        order = np.argsort(-anchor_sim[:, group], axis=0, kind="stable")
        labels = observations[order]
        count = labels.shape[1]
        column = np.arange(count)
        bins = labels[1:] + column * nclass
        q = np.bincount(bins.ravel(), np.repeat(probabilities, count),
                        minlength=count * nclass).reshape(count, nclass)
        omega[group] = 1 + np.square(q).sum(axis=1) - q[column, labels[0]]
    return omega


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def run(bank, archive, human, seed, output, methods=("maxherding", "bootstrap", "second", "gain"),
        extra_weight=None, synthetic_labels=None):
    manifest = json.loads((HERE.parents[1] / "human_grid/annotation_manifest.json").read_text())
    for name in ("clean", "human"):
        if hashlib.sha256((human / (name + ".npy")).read_bytes()).hexdigest() != manifest[name + "_sha256"]:
            raise ValueError(f"Changed CIFAR-100N {name} input")
    train, test, truth, labels = load_inputs(bank, archive, human)
    if synthetic_labels is not None:
        labels = {**labels, **synthetic_labels(labels["clean"])}
    path = archive / "geometry.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != NATIVE_GEOMETRY:
        raise ValueError("Native selector differs")
    spec = importlib.util.spec_from_file_location("native_geometry", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    eligible = np.load(archive / "inputs/eligible.npy")
    pool = np.sort(np.random.default_rng(seed).choice(eligible, 5000, replace=False))
    pool_id = digest(pool)
    z = train[pool]
    sim = np.exp(-np.maximum(0., 2 - 2 * (z @ z.T)))
    np.fill_diagonal(sim, 1.)
    test_sim = test @ z.T
    uniform, _ = native.dense_select(sim, [], None, 2000, np.ones(len(pool)))
    with output.open("x", newline="", buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(("pool_seed", "method", "condition", "budget", "one_nn", "pool_sha256", "acquired_order_sha256"))
        for mode in methods:
            for condition, observations in labels.items():
                acquired = uniform[:100].copy()
                for budget in range(100, 2001, 100):
                    if mode == "maxherding":
                        acquired = uniform[:budget]
                    elif budget > 100:
                        known = observations[pool[acquired]]
                        if mode == "gain":
                            omega = gain_weights(sim, acquired, known)
                        elif mode in ("second", "bootstrap"):
                            omega = target_weights(sim, acquired, known, mode)
                        else:
                            omega = extra_weight(mode, sim, acquired, known)
                        picks, _ = native.dense_select(sim, acquired, None, 100, omega)
                        acquired = np.r_[acquired, picks]
                    nearest = acquired[np.argmax(test_sim[:, acquired], axis=1)]
                    acc = 100 * np.mean(observations[pool[nearest]] == truth)
                    writer.writerow((seed, mode, condition, budget, acc, pool_id, digest(pool[acquired])))
                print(seed, mode, condition, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.bank, args.archive, args.human, args.seed, args.output)
