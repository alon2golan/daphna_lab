"""Join five test accuracies on identical ordered rows, labels and training settings."""
import json

import pandas as pd
from readouts import BUDGETS, CASES, HERE, METHODS

KEY=["condition","budget","method","membership_key","annotation_sha256","seed"]
HEADS=["local","global","one_nn","mlp","five_nn"]
BASE=HERE.parents[1]/"adaptive_coverage/split_20261208/exports"


def write(dest,frame):
    temp=dest.with_suffix(".pending")
    frame.to_csv(temp,index=False,float_format="%.6f")
    temp.replace(dest)


def report():
    panels=[]
    for bank in ("barlow","moco"):
        out=HERE/bank
        if not (out/"primary.csv").is_file():continue
        audit=json.loads((out/"readout_audit.json").read_text())
        assert audit["bank"]==bank and audit["annotations"]["cifar100n"]=="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
        neural=pd.read_csv(BASE/bank/"accuracy.csv")
        neural=neural[neural.method.isin(METHODS)].copy()
        assert len(neural)==len(BUDGETS)*len(CASES)*len(METHODS)==600
        features=pd.read_csv(out/"primary.csv")
        panels.append(join(features,neural,bank,audit))
        cal=out/"calibrated.csv"
        if cal.is_file():
            x=pd.read_csv(cal)
            radius=json.loads((out/"calibration.json").read_text())["radius"]
            assert x.method.eq("pc_calibrated").all() and x.radius.eq(radius).all()
            files=sorted((out/"native").glob("*.csv"))
            if radius==.65:
                fits=neural[neural.method.eq("probcover")].assign(method="pc_calibrated")
            elif files:
                fits=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
            else:
                fits=neural.iloc[:0]
            panels.append(join(x,fits,bank,audit,partial=True))
    combined=pd.concat(panels,ignore_index=True).sort_values(["bank","method","condition","budget"])
    assert not combined.duplicated(["bank","method","condition","budget","seed"]).any()
    assert combined.groupby("condition").annotation_sha256.nunique().eq(1).all()
    combined["draw"]=0
    order=["bank","method","condition","budget","seed","draw","membership_key","annotation_sha256","fitted_count",
           *HEADS,"test_count","radius","raw_one_nn"]
    write(HERE/"accuracy.csv",combined[order])
    counts=combined.groupby(["bank","method"])[HEADS].count().reset_index()
    write(HERE/"coverage.csv",counts)
    print(counts.to_string(index=False))
    return combined


def join(features,neural,bank,audit,partial=False):
    assert features.bank.eq(bank).all() and features.seed.eq(0).all() and features.test_count.eq(10000).all()
    assert features.fitted_count.eq(features.budget).all()
    assert features.condition.map(audit["annotations"]).eq(features.annotation_sha256).all()
    assert features.budget.isin(BUDGETS).all() and features.condition.isin(CASES).all()
    x=features.merge(neural[KEY+["mlp","one_nn"]],on=KEY,how="left",validate="one_to_one")
    if partial:
        assert x.mlp.notna().sum()==len(neural[neural.budget.isin(features.budget)&neural.condition.isin(features.condition)])
        x["one_nn"]=x.one_nn.fillna(x.raw_one_nn)
    else:
        assert x.mlp.notna().all()
    assert (x.one_nn-x.raw_one_nn).abs().lt(1e-5).all()
    for metric in HEADS:
        assert x[metric].dropna().between(0,100).all()
    return x


if __name__=="__main__":
    report()
