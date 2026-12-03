"""Separate the two target-weight components on the original common experiment."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
METHODS = ("maxherding","bootstrap","uncovered_support","outer_bootstrap_support")
KEYS = ["condition","budget","seed","annotation_sha256"]


def main():
    base = pd.read_csv(STUDY.parent/"results/accuracy.csv").query("method in @METHODS")
    hard = pd.read_csv(STUDY/"support/accuracy.csv").query("method in @METHODS")
    out = []
    for metric,file in (("one_nn","one_nn.csv"),("mlp","accuracy.csv")):
        if not (HERE/file).exists():
            continue
        candidate = pd.read_csv(HERE/file).query('method=="outer_bootstrap_support"')
        inputs = pd.concat([base,hard,candidate],ignore_index=True)
        if inputs.groupby("condition").annotation_sha256.nunique().ne(1).any() or not inputs.seed.eq(0).all():
            raise ValueError("Different reference annotations or initialization")
        if inputs.query("budget==100").groupby("condition").membership_key.nunique().ne(1).any():
            raise ValueError("Different warm-start purchase membership")
        table = inputs.pivot(index=KEYS,columns="method",values=metric).reindex(columns=METHODS).dropna()
        if len(table)!=len(candidate):
            raise ValueError("Missing one or more paired checkpoints")
        table["metric"] = metric
        table["H_given_unit"] = table.uncovered_support-table.maxherding
        table["H_given_bootstrap"] = table.outer_bootstrap_support-table.bootstrap
        table["bootstrap_given_unit"] = table.bootstrap-table.maxherding
        table["bootstrap_given_H"] = table.outer_bootstrap_support-table.uncovered_support
        table["interaction"] = table.bootstrap_given_H-table.bootstrap_given_unit
        out.append(table.reset_index())
    if not out:
        return
    all_rows = pd.concat(out,ignore_index=True)
    all_rows.to_csv(HERE/"factorial.csv",index=False,float_format="%.6f")
    primary = all_rows.query("budget>=400")
    effects = ["H_given_unit","H_given_bootstrap","bootstrap_given_unit","bootstrap_given_H","interaction"]
    summary = primary.groupby(["metric","condition"])[effects].mean()
    summary["budgets"] = primary.groupby(["metric","condition"]).size()
    summary.to_csv(HERE/"factorial_summary.csv",float_format="%.6f")
    print(len(all_rows),"matched factorial checkpoints")


if __name__=="__main__":
    main()
