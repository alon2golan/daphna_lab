"""Contrast the released U-Herding selector with the matched geometric candidates."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
KEY = ["scope", "replicate", "condition", "budget", "seed", "annotation_sha256"]
ARMS = {
    "uncovered_support":"support_confirmation",
    "outer_bootstrap_support":"uncertain_draw_confirmation",
    "inner_bootstrap_support":"uncertain_draw_confirmation/inner",
    "probcover":"fresh_probcover",
}


def main():
    baseline = pd.read_csv(ROOT/"accuracy.csv")
    if len(baseline)!=70 or not baseline.method.eq("released_uherding_byol").all():
        raise ValueError("Expected 40 full-curve and 30 five-budget paper evaluations")
    nn = pd.read_csv(ROOT/"one_nn.csv")
    audited = baseline.merge(nn[KEY+["membership_key","one_nn"]], on=KEY+["membership_key"],
                             suffixes=("_native","_replay"), validate="one_to_one")
    if len(audited)!=70:
        raise ValueError("Unmatched released 1NN prediction replay")
    np.testing.assert_allclose(audited.one_nn_native, audited.one_nn_replay, rtol=0, atol=.020001)
    window = baseline[baseline.budget>=400]
    rows = []
    for method, folder in ARMS.items():
        file = STUDY/folder/"accuracy.csv"
        if not file.exists():
            continue
        data = pd.read_csv(file)
        frame = window.merge(data[data.method.eq(method)], on=KEY, suffixes=("_paper","_candidate"),
                             validate="one_to_one")
        for (scope, fold, condition), part in frame.groupby(["scope","replicate","condition"]):
            numbers = sorted(part.budget)
            expected = list(range(400,2001,100)) if scope=="primary" else [400,800,1200,1600,2000]
            if numbers!=expected:
                continue
            for metric in ("mlp","one_nn"):
                candidate, paper = part[metric+"_candidate"], part[metric+"_paper"]
                diff = (candidate-paper).round(7)
                wins = int(diff.gt(0).sum())
                rows.append(dict(scope=scope,replicate=fold,condition=condition,method=method,metric=metric,
                                 budgets=len(part),candidate=candidate.mean(),released_u=paper.mean(),
                                 gain_pp=diff.mean(),wins=wins,ties=int(diff.eq(0).sum()),
                                 passes=bool(diff.mean()>=.5-1e-9 and wins>=(14 if scope=="primary" else 4))))
    if rows:
        pd.DataFrame(rows).to_csv(ROOT/"paired_summary.csv",index=False,float_format="%.6f")
    print(len(rows),"complete paper-reference contrasts")


if __name__ == "__main__":
    main()
