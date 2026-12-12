"""Verify the independent trajectories and judge the signed-margin acquisition on native scores."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from peer import ROOT,CASES,DATA,METHODS,checked_inputs

REGIMES={"Clean":["clean"],"Symmetric 20–50%":[f"sym{x}" for x in (20,30,40,50)],
         "Asymmetric 20–50%":[f"asym{x}" for x in (20,30,40,50)],"CIFAR-100N":["cifar100n"]}


def main():
    rows,conds=checked_inputs()
    pairs=pd.read_csv(ROOT/"paired.csv")
    scores=pd.read_csv(ROOT/"accuracy.csv")
    assert len(scores)==360 and scores.metric.eq("mlp").sum()==80
    assert len(pairs)==1620
    share=np.load(DATA/"orders/maxherding.npy")[:100]
    saved=[]
    traces=[]
    for case,(draw,pin,y) in conds.items():
        for method in ["uherding",*METHODS]:
            arch=ROOT/("u_replay" if method=="uherding" else "orders")/f"{case}_{method}.npz"
            with np.load(arch) as f:
                order=f["local"]
                np.testing.assert_array_equal(f["rows"],rows[order])
                np.testing.assert_array_equal(f["known"],y[order])
            np.testing.assert_array_equal(order[:100],share)
            assert len(np.unique(order))==len(order)==1400
            if method=="uherding":
                np.testing.assert_array_equal(order,np.load(DATA/"orders"/f"uherding_{case}_{draw}.npy"))
            for b in range(100,1400,100):
                cert=json.loads((ROOT/"rounds"/f"{case}_{method}_{b}.json").read_text())
                assert cert["annotation_sha256"]==pin and cert["input_labels"]==b
                np.testing.assert_array_equal(cert.pop("picked_local_rows"),order[b:b+100])
                traces.append(cert)
            saved.append(dict(condition=case,draw=draw,method=method,annotation_sha256=pin,
                selected_rows_sha256=hashlib.sha256(rows[order].astype("<i8").tobytes()).hexdigest()))
    pd.DataFrame(saved).to_csv(ROOT/"order_hashes.csv",index=False)
    pd.DataFrame(traces).to_csv(ROOT/"run_diagnostics.csv",index=False)
    rows=[]
    for scope,group in REGIMES.items():
        for changed in (False,True):
            part=pairs[pairs.condition.isin(group)]
            if changed:
                part=part[part.budget>100]
            for (method,ref,metric),q in part.groupby(["method","reference","metric"]):
                expected=len(group)*((4 if metric=="mlp" else 14)-int(changed))
                assert len(q)==expected
                rows.append(dict(family=scope,scope="after100" if changed else "all",method=method,reference=ref,
                    metric=metric,comparisons=len(q),wins=int(q.delta_pp.gt(0).sum()),
                    ties=int(q.delta_pp.eq(0).sum()),mean_pp=q.delta_pp.mean()))
    summary=pd.DataFrame(rows)
    summary.to_csv(ROOT/"regimes.csv",index=False,float_format="%.6f")
    gates=[]
    primary=pairs.query("method=='signed_peer' and metric=='mlp' and budget>100")
    for case in CASES:
        one=primary[primary.condition==case].groupby("reference").delta_pp.agg(gain="mean",wins=lambda a:(a>0).sum())
        mech=one.loc["uherding","wins"]>=2 and one.loc["uherding","gain"]>=.5 and one.loc["rescue_peer","gain"]>0
        core=one.loc["best_three","wins"]>=2 and one.loc["best_three","gain"]>=.5
        gates.append(dict(condition=case,mechanism=bool(mech),published_comparison=bool(core),passed=bool(core and mech)))
    pd.DataFrame(gates).to_csv(ROOT/"gates.csv",index=False)
    def value(regime,ref,method="signed_peer",scope="after100"):
        row=summary[(summary.family==regime)&(summary.scope==scope)&(summary.metric=="mlp")&
                    (summary.method==method)&(summary.reference==ref)].iloc[0]
        return f"{row.wins}/{row.comparisons}, {row.mean_pp:+.2f}"
    text=["# Graph-peer U-Herding on CIFAR-100 SimCLR","",
        "At a disagreement with the 50-neighbor graph, the signed rule changes the original calibrated U-Herding weight from 1−m to 1+m. The rescue ablation changes it to 1. On agreement all three use 1−m. All arms use their own history and keep each acquired annotation. Each of the ten original U orders reproduced all 1,400 selections.","",
        "The table shows strict wins / matched comparisons and mean accuracy difference in points with the original 300-epoch MLP. The first three columns use 400, 800 and 1,400 labels. The last also includes the shared 100-label start. The best reference is chosen at each budget from original MaxHerding, U-Herding and fixed-radius ProbCover.","",
        "| Setting | Signed vs U | Signed vs best reference | Signed vs rescue | Signed vs best, all 4 budgets |",
        "|---|---:|---:|---:|---:|"]
    for scope in REGIMES:
        text.append("| "+" | ".join([scope,value(scope,"uherding"),value(scope,"best_three"),
            value(scope,"rescue_peer"),value(scope,"best_three",scope="all")])+" |")
    passes=[g["condition"] for g in gates if g["passed"]]
    cohorts=pd.read_csv(ROOT/"retrospective_cohorts.csv")
    subset=cohorts[(cohorts.method=="signed_peer")&(cohorts.input_labels==800)&(cohorts.scope=="eligible_unlabeled")&cohorts.disagreement&cohorts.condition.str.startswith("sym")]
    assert len(subset)==4
    observed=subset["count"].sum()
    text+=["",f"{len(passes)} of ten settings passed both native criteria."+(" Qualifying conditions were "+", ".join(passes)+"." if passes else ""),
           "",f"Across the four symmetric-noise rates at 800 labels, the graph predicted the correct class on {100*subset.peer_correct.sum()/observed:.1f}% of currently unlabeled images where graph and classifier disagreed. The classifier was correct on {100*subset.student_correct.sum()/observed:.1f}%, and both missed the true class on {100*subset.neither_correct.sum()/observed:.1f}%. This diagnostic joins clean benchmark labels only after selection. [Cohort counts](retrospective_cohorts.csv)",
           "","[Preregistered formulas and gate](../PROTOCOL.md) · [Paired budget results](paired.csv) · [All and changed budgets, both metrics](regimes.csv) · [Per-condition decisions](gates.csv) · [Order verification](order_hashes.csv) · [Peer and student diagnostics](run_diagnostics.csv)"]
    (ROOT/"RESULTS.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


if __name__=="__main__":
    main()
