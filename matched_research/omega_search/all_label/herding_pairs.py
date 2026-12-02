"""Export complete, paired all-purchased-label comparisons for the presentation."""
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent
ARMS = ("maxherding", "uherding", "js", "bootstrap")
CONDITIONS = ("clean","cifar100n","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50")
BUDGETS = list(range(100,2001,100))
PRIMARY = (400,800,1200,1600,2000)


def summarize(source, directory):
    d = pd.read_csv(source)
    d = d[d.method.isin(ARMS)].copy()
    if set(d.condition) != set(CONDITIONS) or len(d) != 4*10*20 or d.seed.ne(0).any():
        raise ValueError("Incomplete native herding experiment")
    for (condition, arm), rows in d.groupby(["condition","method"]):
        if sorted(rows.budget) != BUDGETS or rows[["mlp","one_nn","membership_key"]].isna().any().any():
            raise ValueError(f"Missing or duplicate native checkpoint: {condition} {arm}")
    if d.groupby("condition").annotation_sha256.nunique().ne(1).any() or d[d.budget.eq(100)].groupby("condition").membership_key.nunique().ne(1).any():
        raise ValueError("Unmatched noise vector or warm start")
    records = []
    for metric in ("mlp","one_nn"):
        table = d.pivot(index=["condition","budget"],columns="method",values=metric)
        table["metric"] = metric
        for ref in ("maxherding","uherding","js"):
            table[f"vs_{ref}_pp"] = (table.bootstrap-table[ref]).round(5)
        records.append(table.reset_index())
    paired=pd.concat(records,ignore_index=True)
    paired.to_csv(directory/"herding_paired.csv",index=False)
    means=[]
    for cohort, mask in (("primary",paired.budget.isin(PRIMARY)),("requested",paired.budget.ge(400)),("all",paired.budget.ge(100))):
        for (metric,condition), g in paired[mask].groupby(["metric","condition"]):
            for ref in ("maxherding","uherding","js"):
                diff=g[f"vs_{ref}_pp"]
                means.append(dict(cohort=cohort,condition=condition,metric=metric,reference=ref,n=len(diff),
                                  mean_pp=round(diff.mean(),5),wins=int((diff>0).sum()),ties=int((diff==0).sum())))
    pd.DataFrame(means).to_csv(directory/"herding_summary.csv",index=False)


if __name__ == "__main__":
    summarize(DIR.parent/"results/accuracy.csv",DIR)
