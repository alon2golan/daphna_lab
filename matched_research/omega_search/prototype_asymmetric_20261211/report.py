"""Pair the asymmetric classifier transfer with original controls by annotation hash."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / "graph_variance_weight_20261211"
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
CORE = ["maxherding", "uherding", "probcover"]
NPC = ["npc_original", "weighted_npc_original"]
BASE = CORE + NPC + ["simple", "one_nn_all"]
WIDER = BASE + ["released_uherding", "pc_calibrated", "typiclust",
                "npc_original_retained_1nn", "weighted_npc_original_retained_1nn"]


def paired(bank, archive):
    directory = ROOT / bank
    if not (directory / "verified.txt").exists():
        raise ValueError(f"Missing frozen geometry replay for {bank}")
    measured = pd.read_csv(directory / "accuracy.csv").set_index(KEY)
    if len(measured) != (70 if bank == "imagenet50" else 84) or not measured.index.is_unique:
        raise ValueError(f"Unexpected checkpoint count for {bank}")
    raw = archive[archive.bank.eq(bank)]
    original = raw[raw.method.eq("maxherding")].set_index(KEY).loc[measured.index]
    if not measured.membership_key.equals(original.membership_key):
        raise ValueError(f"MaxHerding images or observed labels differ for {bank}")
    panel = raw.pivot(index=KEY, columns="method", values="mlp").reindex(measured.index)
    filtered = pd.read_csv(REFERENCE / bank / "npc_native.csv")
    retained = filtered.pivot(index=KEY, columns="method", values="one_nn").add_suffix("_retained_1nn")
    panel = panel.join(retained, how="left").join(measured[["global", "simple", "one_nn_all"]])
    extra = []
    all_label = ["maxherding", "uherding", "probcover", "npc_all_labels", "weighted_npc_all_labels",
                 "released_uherding", "pc_calibrated", "typiclust"]
    nearest = raw.pivot(index=KEY, columns="method", values="one_nn").reindex(columns=all_label).add_suffix("_raw_1nn")
    panel = panel.join(nearest)
    graph_path = ROOT / "diffusion" / bank / "accuracy.csv"
    heads_path = ROOT / "same_labels" / bank / "accuracy.csv"
    npc_path = directory / "npc_retained_simple.csv"
    if all(p.is_file() for p in [graph_path, heads_path, npc_path]):
        graph = pd.read_csv(graph_path).set_index(KEY)
        heads = pd.read_csv(heads_path)
        npc_heads = pd.read_csv(npc_path)
        if not graph.reindex(measured.index).membership_key.equals(measured.membership_key):
            raise ValueError(f"Missing or mismatched graph-diffusion labels for {bank}")
        joined = heads.merge(measured.membership_key.rename("expected_key").reset_index(), on=KEY,
                             how="left", validate="many_to_one")
        if not joined.membership_key.eq(joined.expected_key).all():
            raise ValueError(f"Same-label readouts used different training labels for {bank}")
        original_npc = filtered.set_index(KEY + ["method"])
        npc = npc_heads.assign(method=npc_heads.method.str.replace("_retained_simple", "_original", regex=False)
                               ).set_index(KEY + ["method"])
        if not npc.fit_sha256.equals(original_npc.loc[npc.index].fit_sha256):
            raise ValueError(f"NPC SimpleShot mask mismatch for {bank}")
        replay = pd.read_csv(ROOT.parent / "prototype_diffusion_control_20261211" / bank / "accuracy.csv")
        replay = replay[replay.draw.eq(0) & replay.condition.isin(["clean", "cifar100n"])].set_index(KEY)
        old = graph.loc[replay.index]
        if not replay.membership_key.equals(old.membership_key):
            raise ValueError(f"Original diffusion membership mismatch for {bank}")
        np.testing.assert_allclose(replay.accuracy, old.accuracy, atol=1e-6, rtol=0)
        same = heads.pivot(index=KEY, columns="method", values="accuracy")
        alt = npc_heads.pivot(index=KEY, columns="method", values="accuracy")
        original_heads = pd.read_csv(ROOT.parent / "prototype_readout_controls_20261211" / bank / "accuracy.csv")
        original_heads = original_heads[original_heads.condition.isin(["clean", "cifar100n"])].pivot(
            index=KEY, columns="method", values="accuracy")
        if set(original_heads.columns) != set(same.columns) or len(alt.columns) != 2:
            raise ValueError(f"Missing reference classifiers for {bank}")
        np.testing.assert_allclose(same.loc[original_heads.index, original_heads.columns], original_heads,
                                   atol=1e-6, rtol=0)
        if same.reindex(measured.index).isna().any().any() or alt.reindex(measured.index).isna().any().any():
            raise ValueError(f"Missing reference classifier checkpoint for {bank}")
        panel = panel.join(graph.accuracy.rename("diffusion")).join(same).join(alt)
        extra = ["diffusion", *same.columns, *alt.columns]
    rows = []
    comparisons = [
        *((name, [name]) for name in dict.fromkeys([*WIDER, "global", *extra])),
        ("best_three", CORE), ("best_seven", BASE), ("best_wider", WIDER),
        ("best_wider_plus_global", [*WIDER, "global"]),
    ]
    if extra:
        all_heads = [*BASE, *retained.columns, *nearest.columns, *extra]
        whole = list(dict.fromkeys([*WIDER, *all_heads]))
        comparisons.extend([("best_with_diffusion", all_heads), ("complete_external", whole),
                            ("complete_external_plus_global", [*whole, "global"])])
    for name, members in comparisons:
        controls = panel.reindex(columns=members).dropna()
        if controls.empty:
            continue
        best = controls.max(axis=1)
        candidate = measured.loc[controls.index, "local_overall"]
        rows.append(pd.DataFrame({
            "candidate_accuracy": candidate, "reference_accuracy": best,
            "winning_reference": controls.idxmax(axis=1),
            "delta_pp": (candidate - best).round(6), "reference": name,
        }).reset_index())
    return pd.concat(rows, ignore_index=True)


def build():
    archive = pd.read_csv(REFERENCE / "accuracy.csv")
    data = pd.concat([paired(bank, archive) for bank in ("byol", "simclr", "imagenet50")])
    if data.duplicated([*KEY, "reference"]).any() or not np.isfinite(data.delta_pp).all():
        raise ValueError("Invalid paired rows")
    summary = []
    for scope, group, expected in [("four", data[data.budget.isin([100, 400, 800, 1400])], 4),
                                   ("fourteen", data, 14)]:
        for (bank, case, ref), part in group.groupby(["bank", "condition", "reference"]):
            summary.append(dict(bank=bank, condition=case, reference=ref, scope=scope,
                                budgets=len(part), expected=expected, wins=int((part.delta_pp > 0).sum()),
                                mean_pp=part.delta_pp.mean(), complete=len(part) == expected))
    data.to_csv(ROOT / "paired.csv", index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(ROOT / "summary.csv", index=False, float_format="%.6f")
    # The original symmetric experiments have their own, fully measured diffusion panel.
    shown = ["maxherding", "global", "best_seven", "best_wider", "complete_external", "best_with_diffusion"]
    overview = data[data.reference.isin(shown)]
    source = pd.read_csv(ROOT.parent / "prototype_maxherding_20261211" / "paired.csv")
    original = source[source.bank.isin(data.bank.unique()) & source["sample"].eq("official_test")
                      & source.candidate.eq("maxherding_local") & source.condition.str.startswith("sym")
                      & source.reference.isin(["maxherding", "global"])]
    expanded = pd.read_csv(ROOT.parent / "prototype_diffusion_control_20261211" / "paired.csv")
    expanded = expanded[expanded.bank.isin(data.bank.unique()) & expanded.draw.eq(0)
                        & expanded.candidate.eq("maxherding_local") & expanded.reference.eq("best_including_diffusion")]
    combined = pd.concat([part[overview.columns] for part in (overview, original, expanded)], ignore_index=True)
    if combined.duplicated([*KEY, "reference"]).any():
        raise ValueError("Duplicated scorecard references")
    scores = combined.groupby(KEY).candidate_accuracy
    if len(scores) != 406 or (scores.max() - scores.min()).abs().max() > 1e-5:
        raise ValueError("Scorecard sources disagree on budgets or candidate accuracy")
    combined.to_csv(ROOT / "overview.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    build()
