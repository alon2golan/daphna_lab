"""Compare directed reachability with two walks meeting in the train pool."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import npc, verified_fit


def operators(neighbors, heldout):
    n = len(neighbors)
    # An incoming vote from h row sources reaches their k destinations.
    dest = neighbors.ravel()
    src = np.repeat(np.arange(n, dtype=np.int32), neighbors.shape[1])
    order = np.argsort(dest, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(dest[order]) != 0])
    keys = dest[order][starts]

    def forward(x):
        return np.concatenate([x[b].sum(axis=1) for b in np.array_split(neighbors, 32)])

    def reverse(x):
        out = np.zeros_like(x)
        # Splitting channels keeps the gather below 100 MB.
        for i in range(0, x.shape[1], 16):
            out[keys, i : i + 16] = np.add.reduceat(
                x[src[order], i : i + 16], starts, axis=0
            )
        return out

    def project(x):
        return np.concatenate([x[b].sum(axis=1) for b in np.array_split(heldout, 8)])

    return forward, reverse, project


def predictions(ops, n, ids, labels):
    forward, reverse, project = ops
    classes, inverse = np.unique(labels, return_inverse=True)
    basis = np.zeros((n, len(classes)), dtype=np.float32)
    basis[ids, inverse] = 1
    for name, step in (("directed", forward), ("meeting", reverse)):
        reference = basis
        for _ in range(3):
            reference = step(reference)
        length = np.sqrt(np.einsum("ij,ij->j", reference, reference, dtype=np.float64))
        votes = project(forward(forward(reference)))
        yield name, classes[votes.argmax(1)]
        yield name + "_angular", classes[(votes / np.maximum(length, 1)).argmax(1)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "truth", "graph", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument(
        "--conditions", choices=npc.CONDITIONS, nargs="+", default=npc.CONDITIONS
    )
    p.add_argument("--budgets", type=int, nargs="+", default=npc.BUDGETS)
    args = p.parse_args()
    if npc.file_sha256(args.truth) != npc.BANK_HASHES["test_targets"]:
        raise ValueError("Wrong test split")
    truth = np.load(args.truth)
    with np.load(args.graph) as f:
        neighbors = f["neighbors"]
        ops = operators(neighbors, f["heldout"])
    out = []
    for seed in args.seeds:
        for cond in args.conditions:
            run = args.runs / f"{cond}_s{seed}"
            for base in json.loads((run / "summary.json").read_text())["cells"]:
                if base["budget"] not in args.budgets:
                    continue
                ids, y = verified_fit(run, base)
                row = dict(
                    condition=cond,
                    seed=seed,
                    budget=base["budget"],
                    fit_sha=base["fit_inputs_sha256"],
                )
                for k, pred in predictions(ops, len(neighbors), ids, y):
                    row[k] = 100 * np.mean(pred == truth)
                out.append(row)
    pd.DataFrame(out).to_csv(args.output, index=False, mode="x")
