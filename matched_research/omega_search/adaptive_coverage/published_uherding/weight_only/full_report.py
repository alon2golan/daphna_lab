"""Score the full curves, separately reporting the newly evaluated 12 native budgets."""
from pathlib import Path

import pandas as pd


HERE=Path(__file__).resolve().parent
SQUARE=[400,800,1200,1600,2000]
PRIOR="released_uherding_byol"
UNIT="released_uherding_unit"
SUPPORT="released_uherding_support"


def main():
    cells=pd.read_csv(HERE/"paired_cells.csv")
    old=pd.read_csv(HERE/"five_budget_accuracy.csv")
    current=pd.read_csv(HERE/"accuracy.csv")
    key=["condition","method","budget","seed","annotation_sha256","membership_key"]
    same=old.merge(current,on=key,suffixes=("_frozen","_full"),validate="one_to_one")
    if len(old)!=100 or len(same)!=100 or len(current)!=400 or not (same.mlp_frozen==same.mlp_full).all():
        raise ValueError("Expanded grid must retain every original observed primary outcome")
    focused=cells[cells.candidate.eq(SUPPORT)]
    summaries,scopes=[],[]
    for metric in ("mlp","one_nn"):
        sample=focused[focused.metric.eq(metric)]
        for tag,n,minwins in (("all17",17,14),("new12",12,10),("original5",5,4)):
            selected=sample[sample.budget.between(400,2000)].copy()
            if tag=="new12":
                selected=selected[~selected.budget.isin(SQUARE)]
            elif tag=="original5":
                selected=selected[selected.budget.isin(SQUARE)]
            flags={}
            for c,group in selected.groupby("condition"):
                pivot=group.pivot(index="budget",columns="reference",values="delta_pp")
                if len(pivot)!=n or pivot.isna().any().any() or len(pivot.columns)!=4:
                    raise ValueError("Incomplete expanded curve")
                simultaneous=int(pivot[[PRIOR,UNIT]].gt(0).all(axis=1).sum())
                passed=(pivot.mean()>=.5-1e-10)&(pivot.gt(0).sum()>=minwins)
                flags[c]=bool(passed[[PRIOR,UNIT]].all())
                for ref in pivot:
                    s=pivot[ref]
                    summaries.append(dict(metric=metric,scope=tag,condition=c,reference=ref,budgets=n,mean_pp=s.mean(),
                                          wins=s.gt(0).sum(),ties=s.eq(0).sum(),losses=s.lt(0).sum(),joint_native_control_wins=simultaneous,
                                          passes=bool(passed[ref])))
            sy=[f"sym{i}" for i in (20,30,40,50)]
            asym=[f"asym{i}" for i in (20,30,40,50)]
            if set(flags)!={"clean","cifar100n",*sy,*asym}:
                raise ValueError("Missing full-grid conditions")
            scopes.append(dict(metric=metric,scope=tag,passing_conditions=",".join(sorted(c for c,v in flags.items() if v)),
                               asymmetric=all(flags[c] for c in asym),symmetric=all(flags[c] for c in sy),
                               clean_plus_six=flags["clean"] and sum(flags[c] for c in sy+asym)>=6,human=flags["cifar100n"]))
    pd.DataFrame(summaries).to_csv(HERE/"full_curve_summary.csv",index=False,float_format="%.6f")
    pd.DataFrame(scopes).to_csv(HERE/"full_curve_decisions.csv",index=False)
    print(pd.DataFrame(scopes).to_string(index=False))


if __name__=="__main__":
    main()
