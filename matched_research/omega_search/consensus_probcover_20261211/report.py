"""Score only complete matched comparisons for the two readouts, with ties counted separately."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
CORE = ["pc_calibrated", "probcover", "maxherding", "uherding"]
EXTRA = ["npc", "weighted_npc"]
ARM = "pc_consensus_target"
KEY = ["condition", "budget", "seed", "annotation_sha256"]


def compare(bank, head):
    folder = ROOT / bank
    path = folder / ("nearest.csv" if head == "one_nn" else "accuracy.csv")
    if not path.exists():
        return []
    data = pd.read_csv(path)
    if head == "mlp":
        pilot = pd.read_csv(DATA / "balanced_coverage_20261211/pilot_accuracy.csv")
        raw_pc = pilot[pilot.bank.eq(bank) & pilot.method.eq(CORE[0])]
        data = pd.concat([data, raw_pc], ignore_index=True)
    candidate = data[data.method.eq(ARM)].set_index(KEY)[head]
    conditions = ["clean", "sym20", "sym30", "sym40", "sym50"] + ([] if bank == "imagenet50" else ["cifar100n"])
    grid = list(range(100, 1401, 100)) if head == "one_nn" else [100, 400, 800, 1400]
    expected = {(condition, budget) for condition in conditions for budget in grid}
    assert candidate.index.is_unique and set(zip(*[candidate.index.get_level_values(k) for k in KEY[:2]])) == expected
    assert set(candidate.index.get_level_values("seed")) == {0}
    archive = pd.read_csv(DATA / f"adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv")
    names = CORE[1:] + EXTRA
    control = pd.concat([data[data.method.eq(CORE[0])], archive[archive.method.isin(names)]])
    table = control.pivot(index=KEY, columns="method", values=head).reindex(index=candidate.index, columns=CORE+EXTRA)
    if table.isna().any().any():
        raise ValueError(f"Missing matched control on {bank}/{head}")
    if head == "one_nn":
        pilot = pd.read_csv(DATA / "balanced_coverage_20261211/pilot_accuracy.csv")
        verify = pilot[pilot.bank.eq(bank) & pilot.method.eq("pc_calibrated")].set_index(KEY)[head]
        both = table.pc_calibrated.index.intersection(verify.index)
        assert len(both) == 4 * len(conditions)
        # CPU BLAS and the native 1NN can break a last-bit cosine tie differently.
        if (table.pc_calibrated.loc[both] - verify.loc[both]).abs().max() > 100 / (2500 if bank == "imagenet50" else 10000) + 1.e-8:
            raise ValueError("Raw calibrated ProbCover accuracy differs by more than one image")
    pairs = []
    for ref, names in [(r, [r]) for r in CORE + EXTRA] + [("best_four", CORE), ("best_with_npc", CORE+EXTRA)]:
        rows = table[names]
        best = rows.max(axis=1)
        pairs.append(pd.DataFrame({"candidate_accuracy": candidate, "reference_accuracy": best, "winning_reference": rows.idxmax(axis=1),
                                   "delta_pp": (candidate - best).round(6)}).reset_index().assign(bank=bank, head=head, reference=ref))
    return pairs


if __name__ == "__main__":
    parts = [part for bank in ["byol", "simclr", "imagenet50"] for head in ["one_nn", "mlp"] for part in compare(bank, head)]
    if parts:
        paired = pd.concat(parts, ignore_index=True)
        paired.to_csv(ROOT / "paired.csv", index=False, float_format="%.6f")
        stats = paired.groupby(["bank","head","reference","condition"]).delta_pp.agg(
            budgets="size", wins=lambda d:d.gt(0).sum(), ties=lambda d:d.eq(0).sum(), mean_pp="mean").reset_index()
        needed = stats["head"].map({"one_nn":12, "mlp":3})
        stats["passed"] = stats.wins.ge(needed) & stats.mean_pp.round(6).ge(.50)
        stats.to_csv(ROOT / "summary.csv", index=False, float_format="%.6f")
