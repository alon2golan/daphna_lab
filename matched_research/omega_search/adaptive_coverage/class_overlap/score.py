"""Audit the three identical-prefix references and apply the prespecified fork rule."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
KEY = ["condition", "budget", "seed", "annotation_sha256", "shared_prefix", "reference_key"]
ARM = "class_overlap_support"
CONF = "sorted_overlap_support"


def score():
    branches = pd.read_csv(ROOT/"pairs.csv")
    hard = pd.read_csv(ROOT.parent/"agreement_mix/pairs.csv").query('method=="hard_endpoint"')
    selected = branches[branches.method==ARM].merge(
        branches[branches.method==CONF], on=KEY, validate="one_to_one", suffixes=("", "_confidence"))
    selected = selected.merge(hard, on=KEY, validate="one_to_one", suffixes=("", "_hard"))
    if (len(selected)!=30 or set(selected.budget)!={400,1200,2000}
            or selected.groupby("condition").size().ne(3).any() or selected.condition.nunique()!=10):
        raise ValueError("The 30 three-way paired forks are incomplete")
    rows = []
    for metric in ("mlp","one_nn"):
        refs = ["u_"+metric, metric+"_hard", metric+"_confidence"]
        for other in ("_hard","_confidence"):
            np.testing.assert_allclose(selected["u_"+metric], selected["u_"+metric+other], rtol=0, atol=1e-8)
        difference = selected[refs].rsub(selected[metric], axis=0).round(8)
        for group in [*sorted(selected.condition.unique()),"all","symmetric","asymmetric"]:
            if group == "all":
                use = np.ones(len(selected),dtype=bool)
            elif group in ("symmetric","asymmetric"):
                use = selected.condition.str.startswith("sym" if group=="symmetric" else "asym")
            else:
                use = selected.condition.eq(group)
            d = difference[use]
            baseline, direct, control = refs
            rows.append(dict(metric=metric, group=group, pairs=len(d), candidate_accuracy=selected.loc[use,metric].mean(),
                             u_gain_pp=d[baseline].mean(), u_wins=(d[baseline]>0).sum(),
                             hard_gain_pp=d[direct].mean(), hard_wins=(d[direct]>0).sum(),
                             confidence_gain_pp=d[control].mean(), confidence_wins=(d[control]>0).sum()))
    report = pd.DataFrame(rows)
    report.to_csv(ROOT/"summary.csv",index=False,float_format="%.5f")
    native = report[report.metric=="mlp"].set_index("group")
    all_rows = native.loc["all"]
    overall = (all_rows.u_gain_pp>=.2-1e-8 and all_rows.u_wins>=18 and native.loc["clean","u_wins"]>=2
               and all_rows.hard_gain_pp>0 and all_rows.confidence_gain_pp>0)
    def family_pass(family, prefix):
        scores = native.loc[family]
        return bool((native.loc[[prefix+str(x) for x in (20,30,40,50)],"u_gain_pp"]>0).all()
                    and scores.u_gain_pp>=.2-1e-8 and scores.u_wins>=8
                    and scores.hard_gain_pp>0 and scores.confidence_gain_pp>0)
    print("Promote after the neural forks:", dict(overall=bool(overall),
          symmetric=family_pass("symmetric","sym"), asymmetric=family_pass("asymmetric","asym")))


if __name__ == "__main__":
    score()
