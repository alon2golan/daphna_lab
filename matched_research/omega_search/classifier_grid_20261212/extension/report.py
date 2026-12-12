"""Verify the shared 1,400-label prefix, then export only new measurements."""
import json
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"extra"))
from readouts import CASES

KEY=["condition","budget","method","membership_key","annotation_sha256","seed"]


def report():
    tables=[]
    for bank in ("byol","simclr"):
        folder=HERE/bank
        if not (folder/"readouts.csv").exists():
            continue
        x=pd.read_csv(folder/"readouts.csv")
        c=json.loads((folder/"calibration.json").read_text())
        assert c["bank"]==bank and c["radius"]==.5 and c["realized_purity"]>=.95
        assert x.condition.map(c["annotations"]).eq(x.annotation_sha256).all()
        assert c["annotations"]["cifar100n"]=="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
        assert x.bank.eq(bank).all() and x.seed.eq(0).all() and x.method.eq("pc_calibrated").all()
        assert x.budget.eq(x.fitted_count).all() and x.test_count.eq(10000).all() and x.radius.eq(.5).all()
        assert set(x.condition)==set(CASES)
        for _,g in x.groupby("condition"):
            assert sorted(g.budget)==list(range(1400,2001,100))
        main=pd.read_csv(HERE.parent/"main"/bank/"accuracy.csv")
        overlap=x[x.budget.eq(1400)].merge(main,on=KEY,validate="one_to_one",suffixes=("","_prior"))
        assert len(overlap)==10
        diffs={v:(overlap[v]-overlap[v+"_prior"]).abs().max() for v in ("local","global","one_nn","five_nn")}
        print(bank,"largest 1400 replay differences",diffs)
        assert max(diffs.values())<1e-5
        extra=x[x.budget.gt(1400)].copy()
        files=sorted((folder/"native").glob("*.csv"))
        if files:
            native=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
            extra=extra.merge(native,on=KEY,how="left",validate="one_to_one",suffixes=("","_native"))
            have=extra.mlp.notna()
            assert have.sum()==len(native) and extra.mlp[have].between(0,100).all()
            assert (extra.one_nn[have]-extra.one_nn_native[have]).abs().lt(1e-5).all()
            extra=extra.drop(columns="one_nn_native")
        else:
            extra["mlp"]=float("nan")
        tables.append(extra)
    if not tables:
        return
    d=pd.concat(tables,ignore_index=True).sort_values(["bank","condition","budget"])
    assert not d.duplicated(["bank","condition","budget"]).any()
    assert d.groupby("condition").annotation_sha256.nunique().eq(1).all()
    temp=HERE/"accuracy.pending"
    d.to_csv(temp,index=False,float_format="%.6f")
    temp.replace(HERE/"accuracy.csv")
    print(d.groupby("bank")[["local","global","one_nn","five_nn","mlp"]].count())


if __name__=="__main__":
    report()
