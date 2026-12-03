"""Pair the weight-only controls and evaluate the precommitted five-budget decision."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SUPPORT = "released_uherding_support"
UNIT = "released_uherding_unit"
MARGIN = "released_uherding_byol"
CONTEXT = ["uncovered_support", "probcover"]
KEY = ["condition","budget","seed","annotation_sha256"]
FIVE = [400,800,1200,1600,2000]


def summarize():
    originals = pd.read_csv(HERE.parent/"accuracy.csv")
    frozen = pd.read_csv(HERE.parents[1]/"support/accuracy.csv")
    frozen = frozen[frozen.method.eq(CONTEXT[0])]
    probcover = pd.read_csv(HERE.parents[2]/"all_label/probcover_native.csv")
    probcover = probcover[probcover.method.eq("probcover")]
    rows, curves = [], []
    for metric, filename in (("mlp","accuracy.csv"),("one_nn","one_nn.csv")):
        proposals = pd.read_csv(HERE/filename)
        data = pd.concat([proposals, originals, frozen, probcover],ignore_index=True)
        if metric=="one_nn" and len(proposals)!=400:
            raise ValueError("Expected 20 budgets x 10 conditions x two weights")
        if len(proposals) != len(proposals.drop_duplicates(KEY+["method"])):
            raise ValueError("Repeated method checkpoint")
        if set(proposals.method) != {SUPPORT,UNIT} or set(originals.method) != {MARGIN}:
            raise ValueError("Unexpected release arms")
        baseline = data[data.method.isin([SUPPORT,UNIT,MARGIN]) & data.budget.eq(100)]
        if baseline.groupby("condition").membership_key.nunique().ne(1).any():
            raise ValueError("Mismatched released cold start")
        wide = data.pivot(index=KEY,columns="method",values=metric).reindex(columns=[SUPPORT,UNIT,MARGIN,*CONTEXT])
        selected = wide.loc[wide[SUPPORT].notna()]
        required = pd.MultiIndex.from_frame(proposals.loc[proposals.method.eq(SUPPORT),KEY])
        if len(selected)!=len(required) or selected.isna().any().any():
            raise ValueError("Missing or mismatched reference, seed, annotation hash or budget")
        for name, group in selected.groupby(level="condition"):
            if not set(FIVE).issubset(group.index.get_level_values("budget")):
                raise ValueError("Missing a prespecified screening checkpoint")
            for candidate,ref in [(SUPPORT,MARGIN),(SUPPORT,UNIT),(UNIT,MARGIN),*((SUPPORT,c) for c in CONTEXT)]:
                gains = (group[candidate] - group[ref]).round(6)
                for key,delta in gains.items():
                    curves.append(dict(zip(KEY,key),metric=metric,candidate=candidate,reference=ref,
                                       accuracy=group.loc[key,candidate],reference_accuracy=group.loc[key,ref],delta_pp=delta))
                five = gains[gains.index.get_level_values("budget").isin(FIVE)]
                rows.append(dict(condition=name,metric=metric,candidate=candidate,reference=ref,gain_pp=five.mean(),
                                 wins=(five>0).sum(),ties=(five==0).sum(),budgets=len(five),
                                 passes=bool(five.mean()>=.5-1e-10 and (five>0).sum()>=4)))
    curves=pd.DataFrame(curves)
    summary=pd.DataFrame(rows)
    passes=summary[summary.metric.eq("mlp") & summary.candidate.eq(SUPPORT) & summary.reference.isin([MARGIN,UNIT])]
    joint=passes.groupby("condition").passes.all()
    if len(joint)!=10:
        raise ValueError("Expected ten distinct original conditions")
    sym=[f"sym{i}" for i in (20,30,40,50)]
    asym=[f"asym{i}" for i in (20,30,40,50)]
    broad=bool(joint["clean"] and joint[sym+asym].sum()>=6)
    gates=pd.DataFrame([dict(scope="all_symmetric",passes=bool(joint[sym].all())),
                        dict(scope="all_asymmetric",passes=bool(joint[asym].all())),dict(scope="clean_plus_six",passes=broad),
                        dict(scope="fixed_human",passes=bool(joint["cifar100n"]))])
    for name,frame in [("paired_cells",curves),("paired_summary",summary),("decisions",gates)]:
        frame.to_csv(HERE/f"{name}.csv",index=False,float_format="%.6f")
    print(gates.to_string(index=False))


if __name__=="__main__":
    summarize()
