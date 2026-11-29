"""Replay every low-budget prototype prediction directly from the equations in float64."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from low_score import load_episode_bounds
from score import npc


def hellinger(path):
    x = np.load(path, allow_pickle=False).astype(np.float64)
    return np.sqrt(x / x.sum(axis=1, keepdims=True))


def check(root, inputs, graph, evidence):
    u, t = (hellinger(inputs / (k + "_features.npy")) for k in ("train", "test"))
    with np.load(graph, allow_pickle=False) as archive:
        neighbors = archive["neighbors"]
    residual = np.empty_like(u)
    for i in range(0, len(u), 512):
        block = slice(i, i + 512)
        residual[block] = u[block] - u[neighbors[block]].mean(axis=1)
    eig, axes = np.linalg.eigh(np.cov(residual, rowvar=False))
    transform = axes * np.maximum(eig, eig.mean() * 1e-6) ** -0.25
    center = u.mean(axis=0)

    def project(x):
        z = (x - center) @ transform
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    train, test = project(u), project(t)
    expected = pd.read_csv(evidence).set_index(["condition", "seed", "budget"])
    if not expected.index.is_unique or len(expected) != 84:
        raise ValueError("Expected 84 distinct low-budget pairs")
    for seed in (80, 81, 82):
        for condition in npc.CONDITIONS:
            run = root / "runs" / f"{condition}_s{seed}"
            for budget, ids, y, *_ in load_episode_bounds(run, condition, seed):
                classes = np.unique(y)
                means = np.array([train[ids[y == c]].mean(axis=0) for c in classes])
                unit = means / np.linalg.norm(means, axis=1, keepdims=True)
                pred = classes[(test @ unit.T).argmax(axis=1)]
                digest = npc.array_sha256(pred.astype("<i8"))
                key = (condition, seed, budget)
                if digest != expected.at[key, "proto_root_local_sha"]:
                    raise ValueError(f"Direct formula prediction mismatch for {key}")
    print("All 84 prediction arrays match the independent float64 formula.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "graph", "evidence"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    check(args.root, args.inputs, args.graph, args.evidence)
