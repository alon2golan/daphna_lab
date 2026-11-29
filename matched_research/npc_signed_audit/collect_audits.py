"""Verify paired audit artifacts and export the NPC accuracy comparisons."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from audit_fit import CASES, GRAPH_SHA, POLICIES, apply_answers, read
import run_official as npc


def checked_episode(result, archive, replay, truth):
    source = archive / "fit_inputs.npz"
    proof = replay / "audit_inputs.npz"
    if (npc.file_sha256(source) != result["fit_inputs_sha256"]
            or npc.file_sha256(proof) != result["audit_inputs_sha256"]
            or read(replay / "result.json") != result):
        raise ValueError(f"Audit or stock input mismatch in {replay}")
    b = result["budget"]
    r = b // 10
    baseline = read(archive / "baseline_result.json")
    if result["requests"] != r or result["official_pct"] != baseline["accuracy"]:
        raise ValueError(f"Budget or reference accuracy mismatch in {replay}")
    with np.load(source, allow_pickle=False) as stock, np.load(proof, allow_pickle=False) as data:
        acquired, observed = stock["acquired_indices"], stock["observed_labels"]
        np.testing.assert_array_equal(acquired, data["acquired"])
        np.testing.assert_array_equal(observed, data["observed"])
        np.testing.assert_array_equal(np.argsort(stock["aum_scores"], kind="stable")[:r], data["aum_requests"])
        if len(np.intersect1d(data["aum_requests"], data["signed_requests"])) != result["overlap"]:
            raise ValueError(f"Request overlap mismatch in {replay}")
        record = dict(budget=b, requests=r, official_pct=result["official_pct"], overlap=result["overlap"])
        for policy in POLICIES:
            selected, answers, edited, keep = (data[f"{policy}_{field}"] for field in (
                "requests", "answers", "labels", "keep",
            ))
            stats = result["arms"][policy]
            if (selected.shape != (r,) or len(np.unique(selected)) != r or np.any((selected < 0) | (selected >= b))
                    or keep.shape != (b,) or keep.dtype != np.bool_ or keep.sum() != stats["kept"]
                    or not 0 <= stats["accuracy"] <= 100):
                raise ValueError(f"Malformed {policy} proof in {replay}")
            np.testing.assert_array_equal(answers, truth[acquired[selected]])
            np.testing.assert_array_equal(edited, apply_answers(observed, selected, answers))
            if ((edited != observed).sum() != stats["corrected"]
                    or keep[selected].sum() != stats["rechecked_kept"]):
                raise ValueError(f"Count mismatch for {policy} in {replay}")
            record.update({f"{policy}_pct": stats["accuracy"], f"{policy}_kept": stats["kept"],
                           f"{policy}_corrected": stats["corrected"],
                           f"{policy}_rechecked_kept": stats["rechecked_kept"]})
        if np.array_equal(data["aum_labels"], data["signed_labels"]):
            for key in ("kept", "accuracy", "prediction_sha256", "fitted_model_sha256"):
                if result["arms"]["aum"][key] != result["arms"]["signed"][key]:
                    raise ValueError(f"Identical labels did not produce identical fits in {replay}")
            np.testing.assert_array_equal(data["aum_keep"], data["signed_keep"])
    record["delta_pp"] = round(record["signed_pct"] - record["aum_pct"], 8)
    return record


def collect(source, archive, targets, output):
    if npc.file_sha256(targets) != npc.BANK_HASHES["train_targets"]:
        raise ValueError("Canonical answers have changed")
    truth = np.load(targets, allow_pickle=False)
    source_hash = npc.file_sha256(Path(__file__).with_name("audit_fit.py"))
    wrapper_hash = npc.file_sha256(Path(npc.__file__))
    canary = source / "canary"
    identity = read(canary / "identity.json")
    canary_archive = archive / "sym50_s74" / "fits" / "00400"
    base = read(canary_archive / "baseline_result.json")
    if any(identity[key] != base[key] for key in ("kept", "accuracy", "prediction_sha256", "fitted_model_sha256")):
        raise ValueError("Canary did not reproduce the original NPC classifier")
    case_result = read(canary / "00400" / "result.json")
    full_cell = read(source / "sym50_s74" / "00400" / "result.json")
    if case_result["arms"] != full_cell["arms"]:
        raise ValueError("The first paired replay differs from its canary")
    records, groups, artifacts = [], {}, {}
    for condition, seed in CASES:
        case = f"{condition}_s{seed}"
        original = archive / case
        report = source / case / "summary.json"
        summary = read(report)
        if ((summary["condition"], summary["seed"]) != (condition, seed)
                or summary["upstream_commit"] != npc.UPSTREAM_COMMIT
                or summary["source_sha256"] != source_hash or summary["wrapper_sha256"] != wrapper_hash
                or summary["graph_sha256"] != GRAPH_SHA
                or summary["official_summary_sha256"] != npc.file_sha256(original / "summary.json")
                or tuple(row["budget"] for row in summary["rows"]) != npc.BUDGETS):
            raise ValueError(f"Unexpected or incomplete experiment artifacts in {report}")
        artifacts[case] = npc.file_sha256(report)
        for row in summary["rows"]:
            budget = f"{row['budget']:05d}"
            data = checked_episode(row, original / "fits" / budget, source / case / budget, truth)
            record = dict(condition=condition, seed=seed, **data)
            records.append(record)
            groups.setdefault((condition, data["budget"]), []).append(record)
    value_fields = ("official_pct", "aum_pct", "signed_pct", "delta_pp", "aum_corrected", "signed_corrected",
                    "aum_kept", "signed_kept", "aum_rechecked_kept", "signed_rechecked_kept", "overlap")
    means = [dict(condition=condition, budget=budget, seeds=len(pairs), requests=budget // 10,
                  wins=sum(pair["delta_pp"] > 0 for pair in pairs), ties=sum(pair["delta_pp"] == 0 for pair in pairs),
                  **{field: mean(pair[field] for pair in pairs) for field in value_fields})
             for (condition, budget), pairs in groups.items()]
    output.mkdir(parents=True)
    for name, rows in (("per_seed.csv", records), ("by_setting.csv", means)):
        with (output / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    npc.write_json(output / "provenance.json", dict(upstream_commit=npc.UPSTREAM_COMMIT,
                   scorer_sha256=source_hash, wrapper_sha256=wrapper_hash, graph_sha256=GRAPH_SHA,
                   canary_identity_sha256=npc.file_sha256(canary / "identity.json"), cases=artifacts))
    print(f"Verified {len(records)} audit pairs over {len(means)} settings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "targets", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    collect(args.source, args.archive, args.targets, args.output)
