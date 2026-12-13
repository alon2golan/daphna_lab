"""Compare contemporaneous readouts, calibrated controls and independent feature banks separately."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import report as base
from report import CORE,KEY,MATCH,ID,LIB,HERE,GRID,HUMAN,write
from recheck import BUDGETS, METHODS


def additional(features,root,reference,expected_parent):
    files=sorted(root.glob("*/nearest/*.csv"))
    if not files:
        return pd.DataFrame()
    orders=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert orders.bank.isin(features).all() and orders.seed.eq(0).all()
    assert orders[orders.condition.eq("cifar100n")].annotation_sha256.eq(HUMAN).all()
    assert orders.groupby(["bank","method","condition"]).budget.apply(lambda s:tuple(sorted(s))==GRID).all()
    assert not orders.duplicated(ID).any()
    native=sorted(root.glob("*/native/*.csv"))
    if not native:
        return pd.DataFrame()
    scores=pd.concat([pd.read_csv(f) for f in native])
    x=orders.merge(scores[MATCH+["mlp"]],on=MATCH,how="left",validate="one_to_one")
    assert x.mlp.count()==len(scores)
    x["parent"]=x.method.map(expected_parent)
    parent=reference[ID+["membership_key","mlp","one_nn"]].rename(columns={"method":"parent","mlp":"parent_accuracy",
                                                                      "one_nn":"parent_nn","membership_key":"parent_key"})
    paired=x.merge(parent,on=KEY+["parent"],validate="many_to_one")
    assert len(paired)==len(x)
    first=paired.budget.eq(100)
    assert paired.membership_key.eq(paired.parent_key).eq(first).all()
    for m,r in [("mlp","parent_accuracy"),("one_nn","parent_nn")]:
        present=first & paired[m].notna()
        np.testing.assert_allclose(paired.loc[present,m],paired.loc[present,r],atol=1e-5,rtol=0)
    return paired


def radii(scores,reference):
    plain=pd.read_csv(LIB/"radius_winners_20261212/plain_mlp.csv")
    x=additional(["byol","imagenet50"],HERE/"tuned",plain,{"cross_pc":"unit_tuned"})
    if x.empty:return
    old=pd.read_csv(LIB/"radius_product_20261212/accuracy.csv")
    verify=x.merge(old[old.mlp.notna()][MATCH+["mlp"]],on=MATCH,validate="one_to_one")
    assert len(verify)==4*x.groupby(["bank","condition"]).ngroups
    np.testing.assert_allclose(verify.mlp_x,verify.mlp_y,atol=1e-6)
    select=x[x.mlp.notna()].copy()
    select["radius"]=select.bank.map({"byol":.6,"imagenet50":.85})
    select=select.merge(plain[KEY+["maxherding","uherding","released_uherding","best_eight"]],on=KEY,validate="one_to_one")
    select["accuracy"]=select.mlp
    select["origin"]="Test-tuned"
    d=scores[scores.method.isin(["calreg_pc","cross_pc"]) & scores.metric.eq("mlp") & scores.condition.isin(["clean","cifar100n"])].copy()
    d["radius"]=np.where(d.method=="calreg_pc",.5,.65)
    d["origin"]=np.where(d.method=="calreg_pc","Purity","Original")
    columns=KEY+["method","origin","radius","membership_key","accuracy","parent_accuracy",
                 "maxherding","uherding","released_uherding","best_eight"]
    # Each recipe retains identical arms where graphs coincide.
    parts=[d,select,d[(d.method=="cross_pc")&d.bank.eq("simclr")].assign(origin="Test-tuned"),
           d[(d.method=="cross_pc")&d.bank.eq("imagenet50")].assign(origin="Purity")]
    z=pd.concat([g[columns] for g in parts],ignore_index=True)
    # Match the radius within the three- and four-way comparisons. Also keep
    # every historical control in the wider panel, even at a different radius.
    z["best_three"]=z[["maxherding","uherding","parent_accuracy"]].max(axis=1,skipna=False)
    z["best_four"]=z[["best_three","released_uherding"]].max(axis=1,skipna=False)
    z["best_eight"]=z[["best_eight","parent_accuracy"]].max(axis=1,skipna=False)
    for k,name in [("parent_accuracy","parent"),("best_three","best_three"),("best_eight","best_eight")]:
        z[name+"_pp"]=(z.accuracy-z[k]).round(6)
    assert not z.duplicated(KEY+["origin"]).any()
    write(z,HERE/"radius_pairs.csv")


def fresh(scores,reference):
    paths=sorted(HERE.glob("rechecks/*/*/*/current.csv"))
    if not paths:return
    x=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
    x=x.rename(columns={"acquisition_seed":"seed"})
    assert x.seed.eq(0).all() and x.eval_seed.isin([0,1,2]).all()
    assert x.budget.isin(BUDGETS).all() and x.method.isin(METHODS).all()
    assert x.test_count.eq(np.where(x.bank.eq("imagenet50"),2500,10000)).all()
    assert not x.duplicated(ID+["eval_seed"]).any()
    assert x.mlp.between(0,100).all()
    arch=pd.concat([g[ID+["membership_key","mlp"]] for g in [scores,reference]],ignore_index=True)
    current=x.merge(arch.rename(columns={"mlp":"archive_seed0"}),on=ID+["membership_key"],validate="many_to_one")
    assert len(current)==len(x)
    write(current,HERE/"fresh_scores.csv")
    complete=[]
    for name,g in current.groupby(["bank","condition","eval_seed"]):
        assert g.device.nunique()==1
        if len(g)!=len(BUDGETS)*len(METHODS):
            continue
        assert g[g.budget.eq(100)].groupby("membership_key").prediction_sha256.nunique().eq(1).all()
        complete.append(g)
    if not complete:return
    idx=KEY+["eval_seed"]
    wide=pd.concat(complete).pivot(index=idx,columns="method",values="mlp")
    assert wide.notna().all().all()
    rows=[]
    for method in METHODS[3:]:
        parent="probcover" if method.endswith("_pc") else "maxherding"
        row=wide.reset_index()[idx].copy()
        row["method"],row["parent"]=method,parent
        row["accuracy"]=wide[method].values
        row["parent_accuracy"]=wide[parent].values
        row["parent_pp"]=(row.accuracy-row.parent_accuracy).round(6)
        row["best_three"]=wide[CORE].max(axis=1,skipna=False).values
        row["best_three_pp"]=(row.accuracy-row.best_three).round(6)
        rows.append(row)
    pairs=pd.concat(rows,ignore_index=True)
    write(pairs,HERE/"fresh_pairs.csv")
    summary=pairs.groupby(["bank","condition","method","eval_seed"]).parent_pp.agg(
        wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),cells="size",mean_pp="mean").reset_index()
    write(summary,HERE/"fresh_summary.csv")


def encoders():
    extras=pd.read_csv(HERE/"other_controls.csv")
    more=additional(["barlow","moco"],HERE/"other",extras,{"cross_pc":"probcover","cross_max":"maxherding"})
    if more.empty:return
    raw=extras.pivot(index=KEY,columns="method",values="mlp")
    best=raw[CORE].max(axis=1,skipna=False).rename("best_three")
    more=more.join(best,on=KEY)
    for bank,group in more.groupby("bank"):
        meta=json.loads((HERE/"other"/bank/"evaluation_manifest.json").read_text())
        assert meta["reference_memberships"]==84 and meta["replay"]==1400
        assert group.test_count.eq(10000).all()
        more.loc[more.bank==bank,"chosen_parent"]=meta["chosen_parent"]
        more.loc[more.bank==bank,"fraction_supported"]=meta["supported"]
    more["parent_pp"]=(more.mlp-more.parent_accuracy).round(6)
    more["best_three_pp"]=(more.mlp-more.best_three).round(6)
    write(more,HERE/"encoder_pairs.csv")


def main():
    import replicas
    import rule_report
    import radius_report
    scores=pd.read_csv(HERE/"accuracy.csv")
    ref=pd.read_csv(LIB/"graph_variance_weight_20261211/accuracy.csv")
    fresh(scores,ref)
    replicas.main()
    radii(pd.read_csv(HERE/"paired.csv"),ref)
    encoders()
    rule_report.main()
    radius_report.main()
    import vote_report
    vote_report.main()
    import released_panels
    released_panels.main()
    import validation_report
    validation_report.main()
    from ablation_report import export_followup
    export_followup()


if __name__=="__main__":
    main()
