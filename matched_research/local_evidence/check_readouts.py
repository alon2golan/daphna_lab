"""Verify historical reference accuracy and float64 nearest-neighbor parity."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import classify, npc, unit, verified_fit

HERE = Path(__file__).parent
KEY = ["condition", "seed", "budget"]


def check(archive, inputs, output):
    historical = pd.read_csv(HERE.parent / "results/npc_cap/per_seed.csv")
    dev = pd.read_csv(HERE / "evidence/readouts_dev.csv")
    dev = dev.merge(historical, on=KEY, validate="one_to_one")
    if (
        len(dev) != 105
        or not dev.raw6_pct.eq(dev.raw_pct).all()
        or not dev.npc_pct.eq(dev.official_pct).all()
    ):
        raise ValueError("Historical graph or official NPC accuracy differs")
    npc.read_inputs(inputs)
    train, test = (
        unit(np.load(inputs / (k + "_features.npy")).astype(np.float64))
        for k in ("train", "test")
    )
    truth = np.load(inputs / "test_targets.npy")
    fresh = pd.read_csv(HERE / "evidence/readouts_fresh.csv")
    out = []
    for (condition, seed), group in fresh.groupby(["condition", "seed"], sort=False):
        run = archive / "runs" / f"{condition}_s{seed}"
        records = {
            r["budget"]: r
            for r in json.loads((run / "summary.json").read_text())["cells"]
        }
        for row in group.itertuples():
            ids, y = verified_fit(run, records[row.budget])
            pred = classify(test, train[ids], y)
            accuracy = 100 * int((pred == truth).sum()) / len(truth)
            digest = npc.array_sha256(pred.astype("<i8"))
            if accuracy != row.nn_pct or digest != row.nn_sha:
                raise ValueError(
                    f"1NN precision changed predictions for {condition}/{seed}/{row.budget}"
                )
            out.append(
                dict(
                    condition=condition,
                    seed=seed,
                    budget=row.budget,
                    nn_f64_pct=accuracy,
                    nn_f64_sha=digest,
                )
            )
    pd.DataFrame(out).to_csv(output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inputs", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    check(args.archive, args.inputs, args.output)
