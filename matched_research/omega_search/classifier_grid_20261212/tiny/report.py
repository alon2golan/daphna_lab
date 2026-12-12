"""Combine only verified Tiny ImageNet native and classifier measurements."""
from pathlib import Path
import json

import pandas as pd

HERE=Path(__file__).resolve().parent
ARCH=HERE.parents[1]/"prototype_maxherding_20261211/tinyimagenet"
BANK="tinyimagenet"
METHODS=("maxherding","uherding","probcover","pc_calibrated")
KEY=["bank","method","condition","budget","seed","membership_key","annotation_sha256"]
HEADS=["local","global","one_nn","mlp","five_nn"]


def save(frame,path):
    tmp=path.with_suffix(".pending")
    frame.to_csv(tmp,index=False,float_format="%.6f")
    tmp.replace(path)


def report():
    archive=pd.read_csv(ARCH/"references.csv")
    rows=archive[archive["sample"].eq("official_test")&archive.method.isin(METHODS)][KEY+["one_nn_overall"]]
    rows=rows.rename(columns={"one_nn_overall":"one_nn"})
    assert len(rows)==280 and rows.bank.eq(BANK).all() and rows.seed.eq(0).all()
    assert set(rows.condition)=={"clean","sym20","sym30","sym40","sym50"}
    for _,g in rows.groupby(["condition","method"]):
        assert sorted(g.budget)==list(range(100,1401,100))
    rows["radius"]=rows.method.map({"probcover":.65,"pc_calibrated":.4})
    rows["draw"]=0
    rows["fitted_count"]=rows.budget
    rows["test_count"]=10000
    existing=pd.read_csv(ARCH/"accuracy.csv")
    existing=existing[existing["sample"].eq("official_test")].assign(method="maxherding")
    rows=rows.merge(existing[KEY+["local","global"]],how="left",on=KEY,validate="one_to_one")
    assert rows.local.count()==rows["global"].count()==70
    if (HERE/"readouts.csv").exists():
        fresh=pd.read_csv(HERE/"readouts.csv")
        assert fresh.test_count.eq(10000).all() and fresh.budget.eq(fresh.fitted_count).all()
        keys=KEY+["draw","test_count","fitted_count","radius"]
        rows=rows.merge(fresh,on=keys,how="left",validate="one_to_one",suffixes=("","_replay"))
        assert rows.five_nn.count()==len(fresh)
        for h in ("local","global","one_nn"):
            match=rows[h].notna()&rows[h+"_replay"].notna()
            discrepancy=(rows[h]-rows[h+"_replay"])[match].abs()
            if len(discrepancy):
                print(h,"verified",len(discrepancy),"largest replay difference",float(discrepancy.max()))
                assert discrepancy.lt(1e-5).all()
            rows[h]=rows[h].fillna(rows[h+"_replay"])
    else:
        rows["five_nn"]=float("nan")
    files=sorted((HERE/"tinyimagenet/native").glob("*.csv"))
    if files:
        fits=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
        assert fits["sample"].eq("official_test").all() and fits.test_count.eq(10000).all()
        rows=rows.merge(fits[KEY+["mlp","one_nn"]],on=KEY,how="left",validate="one_to_one",suffixes=("","_native"))
        valid=rows.mlp.notna()
        assert valid.sum()==len(fits) and (rows.one_nn-rows.one_nn_native)[valid].abs().le(.020001).all()
    else:
        rows["mlp"]=float("nan")
    for h in HEADS:
        assert rows[h].dropna().between(0,100).all()
    if (HERE/"audit.json").exists():
        audit=json.loads((HERE/"audit.json").read_text())
        assert audit["neighbor_hash"]==json.loads((ARCH/"audit.json").read_text())["neighbor_hash"]
        assert rows.condition.map(audit["annotations"]).eq(rows.annotation_sha256).all()
        assert rows[["local","global","one_nn","five_nn"]].notna().all().all()
    rows=rows[KEY+["draw","fitted_count",*HEADS,"test_count","radius"]].sort_values(["method","condition","budget"])
    save(rows,HERE/"accuracy.csv")
    totals=rows.groupby("method")[HEADS].count().reset_index()
    save(totals,HERE/"coverage.csv")
    print(totals.to_string(index=False))


if __name__=="__main__":
    report()
