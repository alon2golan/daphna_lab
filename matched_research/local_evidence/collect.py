"""Publish only complete, seed-paired grids with identical frozen inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from score import npc

KEYS = ["condition", "seed", "budget"]


def read(path):
    return json.loads(path.read_text())


def check_run(run, condition, seed):
    meta = read(run / "provenance.json")
    if (
        (meta["condition"], meta["seed"], meta["smoke"]) != (condition, seed, False)
        or meta["upstream_commit"] != npc.UPSTREAM_COMMIT
        or meta["input_manifest"]["bank_sha256"] != npc.BANK_HASHES
    ):
        raise ValueError(f"Unexpected reference {run}")
    summary = read(run / "summary.json")
    if tuple(r["budget"] for r in summary["cells"]) != npc.BUDGETS:
        raise ValueError(f"Incomplete budget grid {run}")
    return summary["cells"]


def collect(
    archive, readouts, comparator, transfer, output, proof_file, support_archive=None
):
    pairs = pd.read_csv(readouts).set_index(KEYS).sort_index()
    expected = pd.MultiIndex.from_product(
        [npc.CONDITIONS, (77, 78, 79), npc.BUDGETS], names=KEYS
    )
    if not pairs.index.is_unique or set(pairs.index) != set(expected):
        raise ValueError("Readout grid requires exactly 105 matched cases")
    related = pd.read_csv(comparator).set_index(KEYS).sort_index()
    if not related.index.is_unique or set(related.index) != set(expected):
        raise ValueError("Incomplete published PT+NCM comparison")
    pairs["pt_ncm_pct"] = related["pt_ncm_pct"]
    weighted = pd.read_csv(transfer).set_index(KEYS)
    if not weighted.index.is_unique or set(weighted.index) != set(expected):
        raise ValueError("Incomplete transfer to Weighted NPC")
    pairs = pairs.join(weighted.filter(regex="_pct$"))
    proofs = []
    for condition, seed in sorted(set((k[0], k[1]) for k in expected)):
        case = f"{condition}_s{seed}"
        for arm in ("runs", "credit", "weighted", "support"):
            root = support_archive if arm == "support" and support_archive else archive
            run = root / arm / case
            cells = check_run(run, condition, seed)
            if arm != "runs":
                stamp = read(run / "intervention.json")
                if (stamp["arm"], stamp["condition"], stamp["seed"]) != (
                    arm,
                    condition,
                    seed,
                ):
                    raise ValueError(f"Wrong intervention {run}")
            for rec in cells:
                budget = rec["budget"]
                key = (condition, seed, budget)
                snap = run / "fits" / f"{budget:05d}" / "fit_inputs.npz"
                if npc.file_sha256(snap) != rec["fit_inputs_sha256"]:
                    raise ValueError(f"Acquisition record changed at {snap}")
                if rec != read(snap.with_name("baseline_result.json")):
                    raise ValueError(f"Summary mismatch at {snap}")
                if arm == "runs":
                    geo = read(archive / "fits_geo" / case / f"{budget:05d}.json")
                    if (geo["condition"], geo["seed"], geo["budget"]) != key or geo[
                        "fit_sha"
                    ] != pairs.loc[key, "fit_sha"]:
                        raise ValueError(f"Pair mismatch for {key}")
                    base = geo["arms"]["identity"]
                    if (
                        pairs.loc[key, "npc_pct"] != rec["accuracy"]
                        or rec["fit_inputs_sha256"] != geo["fit_sha"]
                        or any(
                            rec[k] != base[k]
                            for k in (
                                "accuracy",
                                "fitted_model_sha256",
                                "prediction_sha256",
                                "kept",
                            )
                        )
                    ):
                        raise ValueError(f"Failed identity proof for {key}")
                    for method in ("global", "local"):
                        pairs.loc[key, f"lin_{method}_pct"] = geo["arms"][method][
                            "accuracy"
                        ]
                        fitted = geo["arms"][method]
                        proofs.append(
                            dict(
                                condition=condition,
                                seed=seed,
                                budget=budget,
                                arm="lin_" + method,
                                retained=fitted["kept"],
                                accuracy=fitted["accuracy"],
                                fit_sha=geo["fit_sha"],
                                prediction_sha=fitted["prediction_sha256"],
                                model_sha=fitted["fitted_model_sha256"],
                            )
                        )
                else:
                    if (
                        arm == "weighted"
                        and weighted.at[key, "fit_sha"] != rec["fit_inputs_sha256"]
                    ):
                        raise ValueError(f"Wrong Weighted NPC snapshot for {key}")
                    pairs.loc[key, arm + "_pct"] = rec["accuracy"]
                proofs.append(
                    dict(
                        condition=condition,
                        seed=seed,
                        budget=budget,
                        arm=arm,
                        retained=rec["kept"],
                        accuracy=rec["accuracy"],
                        fit_sha=rec["fit_inputs_sha256"],
                        prediction_sha=rec["prediction_sha256"],
                        model_sha=rec["fitted_model_sha256"],
                    )
                )
    scores = pairs.filter(regex="_pct$").reindex(expected)
    if not scores.notna().all().all() or ((scores < 0) | (scores > 100)).any().any():
        raise ValueError("Invalid accuracy")
    scores.round(4).to_csv(output)
    pd.DataFrame(proofs).to_csv(proof_file, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "archive",
        "readouts",
        "comparator",
        "transfer",
        "output",
        "proof_file",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("--support-archive", type=Path)
    a = p.parse_args()
    collect(
        a.archive,
        a.readouts,
        a.comparator,
        a.transfer,
        a.output,
        a.proof_file,
        a.support_archive,
    )
