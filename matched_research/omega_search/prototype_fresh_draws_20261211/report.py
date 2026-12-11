"""Compare only predictors trained and scored on the same annotation draw."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["bank", "draw", "condition", "budget", "seed", "annotation_sha256"]


def report():
    files = sorted(ROOT.glob("20*/*/accuracy.csv"))
    files += [p for p in ROOT.glob("20*/*/partial_accuracy.csv") if not (p.parent / "accuracy.csv").exists()]
    if not files:
        return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    scores = raw.pivot(index=KEY, columns="acquisition", values=["local", "global", "simple", "npc_linear", "retained_1nn"])
    if "npc" not in scores.columns.get_level_values("acquisition"):
        return
    local = scores["local"]["npc"]
    controls = {"local_vs_global": (local, scores["global"]["npc"]), "local_vs_npc": (local, scores["npc_linear"]["npc"])}
    if "weighted_npc" in scores.columns.get_level_values("acquisition"):
        reference = scores[["simple", "npc_linear"]].max(axis=1, skipna=False)
        controls["both_vs_strongest_npc_and_simpleshot"] = (scores["local"].min(axis=1, skipna=False), reference)
    tables = []
    for name, (candidate, control) in controls.items():
        table = pd.concat([candidate.rename("candidate_accuracy"), control.rename("reference_accuracy")], axis=1).dropna()
        if name == "both_vs_strongest_npc_and_simpleshot":
            opts = scores.loc[table.index, ["simple", "npc_linear"]].copy()
            opts.columns = [acq+"_"+head for head, acq in opts.columns]
            winner = opts.idxmax(axis=1)
        else:
            winner = "global" if name == "local_vs_global" else "npc_original"
        tables.append(table.assign(comparison=name, winning_reference=winner,
                                   delta_pp=(table.candidate_accuracy - table.reference_accuracy).round(6)))
    paired = pd.concat(tables).reset_index()
    paired.to_csv(ROOT / "paired.csv", index=False, float_format="%.6f")
    summary = paired.groupby(["bank","draw","condition","comparison"]).delta_pp.agg(
        budgets="size", wins=lambda d: d.gt(0).sum(), ties=lambda d: d.eq(0).sum(), mean_pp="mean").reset_index()
    summary["passed"] = summary.budgets.eq(14) & summary.wins.ge(12) & summary.mean_pp.round(6).ge(.5)
    summary.to_csv(ROOT / "summary.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    report()
