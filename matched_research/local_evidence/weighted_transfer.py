"""Apply the frozen prototype pair to the published Weighted NPC trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prototypes import feature_banks, predict
from score import load_graph, npc, verified_fit


def run(archive, inputs, graph, output):
    npc.read_inputs(inputs)
    load_graph(graph)
    x, t, truth = (
        np.load(inputs / (name + ".npy"), allow_pickle=False)
        for name in ("train_features", "test_features", "test_targets")
    )
    with np.load(graph, allow_pickle=False) as f:
        banks = feature_banks(x, t, f["neighbors"])
    rows = []
    for seed in (77, 78, 79):
        for condition in npc.CONDITIONS:
            case = archive / "weighted" / f"{condition}_s{seed}"
            stamp = json.loads((case / "intervention.json").read_text())
            if stamp["actual_al"] != "weighted_npc" or (
                stamp["condition"],
                stamp["seed"],
            ) != (condition, seed):
                raise ValueError(f"Wrong Weighted NPC acquisition at {case}")
            for r in json.loads((case / "summary.json").read_text())["cells"]:
                ids, y = verified_fit(case, r)
                row = dict(
                    condition=condition,
                    seed=seed,
                    budget=r["budget"],
                    fit_sha=r["fit_inputs_sha256"],
                )
                for name in ("root_global", "root_local"):
                    pred = predict(*banks[name], ids, y)
                    row["weighted_" + name + "_pct"] = (
                        100 * int((pred == truth).sum()) / len(truth)
                    )
                    row["weighted_" + name + "_sha"] = npc.array_sha256(
                        pred.astype("<i8")
                    )
                rows.append(row)
    pd.DataFrame(rows).to_csv(output, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "inputs", "graph", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.archive, args.inputs, args.graph, args.output)
