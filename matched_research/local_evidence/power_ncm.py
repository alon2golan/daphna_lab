"""Inductive PT+NCM from Hu et al., on exactly the retained NPC labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from low_score import load_episode_bounds
from prototypes import predict
from score import npc, unit, verified_fit


def evaluate(archive, inputs, grid, output):
    values = []
    for name in ("train_features", "test_features", "test_targets"):
        path = inputs / (name + ".npy")
        if npc.file_sha256(path) != npc.BANK_HASHES[name]:
            raise ValueError(f"Unexpected input {path}")
        values.append(np.load(path, allow_pickle=False))
    train, test = (unit(np.sqrt(x + 1e-6)) for x in values[:2])
    truth = values[2]
    rows = []
    seeds = (77, 78, 79) if grid == "broad" else (80, 81, 82)
    for seed in seeds:
        for condition in npc.CONDITIONS:
            run = archive / "runs" / f"{condition}_s{seed}"
            if grid == "broad":
                cells = json.loads((run / "summary.json").read_text())["cells"]
                episode = [(r["budget"], *verified_fit(run, r)) for r in cells]
            else:
                episode = [r[:3] for r in load_episode_bounds(run, condition, seed)]
            for budget, ids, y in episode:
                pred = predict(train, test, ids, y, euclidean=True)
                rows.append(
                    dict(
                        condition=condition,
                        seed=seed,
                        budget=budget,
                        pt_ncm_pct=100 * int((pred == truth).sum()) / len(truth),
                        pt_ncm_sha=npc.array_sha256(pred.astype("<i8")),
                    )
                )
    pd.DataFrame(rows).to_csv(output, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inputs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--grid", choices=("broad", "low"), required=True)
    args = p.parse_args()
    evaluate(args.archive, args.inputs, args.grid, args.output)
