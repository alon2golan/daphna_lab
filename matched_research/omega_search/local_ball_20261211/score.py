"""Paired, per-condition joint screen for experimental and archived candidates."""
import argparse
from pathlib import Path
import pandas as pd

REFERENCES = ["maxherding", "uherding", "probcover"]
KEYS = ["condition", "budget", "seed", "annotation_sha256"]
BUDGETS = set(range(100, 1401, 100))


def score(data, bank):
    data = data[data.budget.isin(BUDGETS)]
    if data.groupby(["condition", "seed"]).annotation_sha256.nunique().ne(1).any():
        raise ValueError(f"Annotation mismatch in {bank}")
    rows = []
    for metric in ["mlp", "one_nn"]:
        table = data.pivot(index=KEYS, columns="method", values=metric)
        for method in table.columns.difference(REFERENCES + ["npc", "weighted_npc"]):
            paired = table[[method, *REFERENCES]].dropna()
            for (condition, seed), group in paired.groupby(level=["condition", "seed"]):
                gains = group[REFERENCES].rsub(group[method], axis=0).round(6)
                delta = gains.min(axis=1)
                wins = int(delta.gt(0).sum())
                complete = set(group.index.get_level_values("budget")) == BUDGETS
                row = dict(bank=bank, method=method, metric=metric, condition=condition, seed=seed,
                           paired=len(delta), joint_wins=wins, mean_joint_pp=delta.mean(),
                           passed=complete and wins >= 12 and delta.mean() >= .5)
                for ref in REFERENCES:
                    row[ref + "_wins"] = int(gains[ref].gt(0).sum())
                    row[ref + "_pp"] = gains[ref].mean()
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank")
    parser.add_argument("accuracy", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    score(pd.concat([pd.read_csv(p) for p in args.accuracy]), args.bank).to_csv(
        args.output, index=False, float_format="%.6f")
