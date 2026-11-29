"""Independently reconstruct the noisy annotator for each saved acquisition arm."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score import npc


def check(inputs, broad, low, output, support_archive=None):
    _, successor = npc.read_inputs(inputs)
    clean = np.load(inputs / "train_targets.npy").astype(np.int64)
    rows = []
    for root, seeds, arms, budgets in (
        (broad, (77, 78, 79), ("runs", "weighted", "credit", "support"), npc.BUDGETS),
        (low, (80, 81, 82), ("runs", "weighted_low"), (400,)),
    ):
        for seed in seeds:
            for condition in npc.CONDITIONS:
                noisy = npc.observed_labels(clean, condition, seed, successor)
                for arm in arms:
                    base = (
                        support_archive
                        if arm == "support" and support_archive
                        else root
                    )
                    run = base / arm / f"{condition}_s{seed}"
                    for budget in budgets:
                        snap = run / "fits" / f"{budget:05d}" / "fit_inputs.npz"
                        with np.load(snap, allow_pickle=False) as f:
                            indices = f["acquired_indices"]
                            observed = f["observed_labels"]
                        np.testing.assert_array_equal(observed, noisy[indices])
                        rows.append(
                            dict(
                                seed=seed,
                                condition=condition,
                                arm=arm,
                                budget=budget,
                                pool_sha=npc.array_sha256(noisy),
                                observed_sha=npc.array_sha256(observed),
                            )
                        )
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "broad", "low", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--support-archive", type=Path)
    args = p.parse_args()
    check(args.inputs, args.broad, args.low, args.output, args.support_archive)
