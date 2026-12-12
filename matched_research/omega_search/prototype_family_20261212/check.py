"""Check one classifier, and both family members, on the same rates and budgets across banks."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
BANKS = ["byol", "simclr", "imagenet50"]
KEY = ["bank", "draw", "condition", "budget", "seed", "annotation_sha256"]


def run():
    diffusion = pd.read_csv(LAB / "prototype_diffusion_control_20261211/paired.csv")
    papers = diffusion[diffusion.bank.isin(BANKS) & diffusion.reference.eq("best_including_diffusion")
                       & diffusion.candidate.eq("maxherding_local")].copy()
    previous = LAB / "prototype_maxherding_20261211"
    controls = pd.concat([pd.read_csv(previous / "paired.csv").assign(draw=0),
                          pd.read_csv(previous / "confirmation/paired.csv")], ignore_index=True)
    controls = controls[controls.bank.isin(BANKS) & controls.reference.eq("global")
                        & controls.candidate.eq("maxherding_local") & controls["sample"].eq("official_test")]
    joined = papers.merge(controls[KEY + ["reference_accuracy", "candidate_accuracy"]], on=KEY,
                          validate="one_to_one", how="left", suffixes=("", "_matched"))
    if joined.reference_accuracy_matched.isna().any():
        raise ValueError("Missing matched global prototype")
    np.testing.assert_allclose(joined.candidate_accuracy, joined.candidate_accuracy_matched, atol=1e-5, rtol=0)
    joined["local"] = (joined.candidate_accuracy - joined.reference_accuracy).round(6)
    joined["global"] = (joined.reference_accuracy_matched - joined.reference_accuracy).round(6)
    joined["both_members"] = joined[["local", "global"]].min(axis=1)
    joined["feature_rule"] = np.where(joined.bank.eq("simclr"), joined["global"], joined.local)
    joined["local_above_global_and_external"] = joined.candidate_accuracy - joined[
        ["reference_accuracy", "reference_accuracy_matched"]].max(axis=1)
    joined["local_above_global_and_external"] = joined.local_above_global_and_external.round(6)
    matched = diffusion[diffusion.bank.isin(BANKS) & diffusion.reference.eq("best_with_global_and_diffusion")]
    replay = joined.merge(matched[KEY + ["delta_pp"]], on=KEY, validate="one_to_one")
    np.testing.assert_allclose(replay.local_above_global_and_external, replay.delta_pp_y, atol=1e-5, rtol=0)
    definitions = ["local", "global", "both_members", "feature_rule", "local_above_global_and_external"]
    records = []
    for identifiers, block in joined.groupby(["draw", "condition", "budget", "seed"]):
        draw, case, budget, seed = identifiers
        required = ["byol", "simclr"] if case == "cifar100n" else BANKS
        if sorted(block.bank) != sorted(required):
            raise ValueError(f"Incomplete banks at {identifiers}")
        for definition in definitions:
            row = block.set_index("bank")[definition]
            records.append(dict(draw=draw, condition=case, budget=budget, seed=seed, definition=definition,
                                banks=len(row), min_gain_pp=row.min(), all_positive=bool(row.min() > 0),
                                **{bank: row.get(bank, np.nan) for bank in BANKS}))
    table = pd.DataFrame(records)
    table.to_csv(ROOT / "paired.csv", index=False, float_format="%.6f")
    table["sample"] = np.where(table.draw.eq(0), "original", "fresh")
    table["regime"] = table.condition.replace(dict.fromkeys(["sym20", "sym30", "sym40"], "sym20_40"))
    groups = []
    for name, subset in [("all", table), ("at_least_500", table[table.budget.ge(500)])]:
        summary = subset.groupby(["sample", "regime", "definition"]).min_gain_pp.agg(
            paired="size", all_bank_wins=lambda x: x.gt(0).sum(), mean_worst_bank_pp="mean").reset_index()
        groups.append(summary.assign(budgets=name))
    pd.concat(groups).to_csv(ROOT / "summary.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    run()
