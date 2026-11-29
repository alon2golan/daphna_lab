"""Score all prospectively declared small-budget arms and verify reconstructed episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prototypes import feature_banks, predict
from score import classify, graph_prediction, load_graph, npc, unit

BUDGETS = (100, 200, 300, 400)


def load_episode_bounds(run, cond, seed):
    meta = json.loads((run / "provenance.json").read_text())
    if (
        (meta["condition"], meta["seed"], meta["smoke"]) != (cond, seed, False)
        or meta["upstream_source_sha256"] != npc.UPSTREAM_SOURCE_SHA256
        or meta["input_manifest"]["bank_sha256"] != npc.BANK_HASHES
    ):
        raise ValueError(f"Unexpected episode provenance {run}")
    records = json.loads((run / "summary.json").read_text())["cells"]
    end = next(row for row in records if row["budget"] == 400)
    snap = run / "fits/00400/fit_inputs.npz"
    if npc.file_sha256(snap) != end["fit_inputs_sha256"]:
        raise ValueError("Wrong snapshot")
    with np.load(snap, allow_pickle=False) as f:
        final_order, obs, final_keep = (
            f[k] for k in ("acquired_indices", "observed_labels", "base_keep")
        )
    order = []
    aligned = []
    previous_acc = np.array([])
    for ep, budget in enumerate(BUDGETS):
        directory = run / "official" / f"episode_{ep}"
        active = np.load(directory / "activeSet.npy")
        keep = np.load(directory / "l_set_clean_is_clean.npy")
        acc = np.load(directory / "test_accuracies.npy")
        if (
            active.shape != (100,)
            or keep.shape != (budget,)
            or keep.dtype != np.bool_
            or acc.shape != (ep + 1,)
        ):
            raise ValueError(f"Unexpected episode arrays for {directory}")
        np.testing.assert_allclose(acc[:-1], previous_acc, atol=1e-5, rtol=0)
        previous_acc = acc
        order.extend(active.tolist())
        np.testing.assert_array_equal(order, final_order[:budget])
        if not keep.any():
            raise ValueError(f"No retained labels at {directory}")
        if budget == 400:
            np.testing.assert_array_equal(keep, final_keep)
            np.testing.assert_allclose(acc[-1], end["accuracy"], atol=1e-5, rtol=0)
        clipped = round(float(acc[-1]), 2)
        if abs(clipped - acc[-1]) > 1e-5:
            raise ValueError("Accuracy incompatible with 10000 test examples")
        aligned.append(
            (
                budget,
                final_order[:budget][keep],
                obs[:budget][keep],
                clipped,
                npc.file_sha256(directory / "l_set_clean_is_clean.npy"),
                npc.array_sha256(final_order[:budget]),
            )
        )
    return aligned


def main(args):
    for name in ("train_features", "test_features", "test_targets"):
        if npc.file_sha256(args.inputs / (name + ".npy")) != npc.BANK_HASHES[name]:
            raise ValueError("Frozen input mismatch")
    x, t, truth = (
        np.load(args.inputs / (k + ".npy"))
        for k in ("train_features", "test_features", "test_targets")
    )
    z, v = unit(x.astype(np.float64)), unit(t.astype(np.float64))
    ops = load_graph(args.graph)
    with np.load(args.graph) as f:
        banks = feature_banks(x, t, f["neighbors"])
    out = []
    for seed in (80, 81, 82):
        for cond in npc.CONDITIONS:
            case = f"{cond}_s{seed}"
            stock = load_episode_bounds(args.archive / "runs" / case, cond, seed)
            comparison = args.archive / "weighted_low" / case
            cli = json.loads((comparison / "actual_cli.json").read_text())
            if (
                cli[cli.index("--al") + 1] != "weighted_npc"
                or cli[cli.index("--num_episodes") + 1] != "4"
            ):
                raise ValueError("Wrong published acquisition control")
            alt = load_episode_bounds(comparison, cond, seed)
            for (budget, ids, y, npc_acc, mask_sha, ids_sha), (
                budget2,
                ids2,
                y2,
                wacc,
                wmask,
                wids,
            ) in zip(stock, alt, strict=True):
                if budget != budget2:
                    raise ValueError("Budget mismatch")
                r = dict(
                    condition=cond,
                    seed=seed,
                    budget=budget,
                    retained=len(ids),
                    npc_pct=npc_acc,
                    weighted_pct=wacc,
                    keep_sha=mask_sha,
                    order_sha=ids_sha,
                    weighted_keep_sha=wmask,
                    weighted_order_sha=wids,
                )
                preds = {
                    "nn": classify(v, z[ids], y),
                    "raw6": graph_prediction(*ops, ids, y),
                }
                for name, (a, b) in banks.items():
                    preds["proto_" + name] = predict(
                        a, b, ids, y, euclidean=name == "simple"
                    )
                    if name in ("root_global", "root_local"):
                        preds["weighted_" + name] = predict(a, b, ids2, y2)
                for k, pred in preds.items():
                    r[k + "_pct"] = 100 * int((pred == truth).sum()) / len(truth)
                    r[k + "_sha"] = npc.array_sha256(pred.astype("<i8"))
                out.append(r)
    pd.DataFrame(out).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "inputs", "graph", "output"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
