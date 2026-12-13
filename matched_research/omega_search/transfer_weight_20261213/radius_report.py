"""Distinguish matching a tuned graph from competing with an optimized selector."""
import json
import numpy as np
import pandas as pd

from report import HERE,LIB,KEY,GRID,HUMAN,write
from tasks import BANKS

SCAN=LIB/"radius_screen_20261212"
RAD=KEY+["radius"]
ID=RAD+["method"]
FIELDS=["membership_key","mlp","one_nn"]
REFERENCE="plain"


def unique(data,keys):
    x=data[keys+FIELDS].copy()
    x[["mlp","one_nn"]]=x[["mlp","one_nn"]].round(6)
    assert x.seed.eq(0).all() and x.membership_key.str.fullmatch("[0-9a-f]{64}").all()
    assert x[x.condition.eq("cifar100n")].annotation_sha256.eq(HUMAN).all()
    d=x.groupby(keys,dropna=False)
    for c in FIELDS:
        n=d[c].nunique()
        assert not n.gt(1).any(),(c,n[n>1].head())
    return d.first().reset_index()


def read(name):
    return pd.read_csv(LIB/(name+"_20261212")/"accuracy.csv")


def collect():
    scan=pd.concat([pd.read_csv(SCAN/bank/"accuracy.csv") for bank in BANKS],ignore_index=True)
    assert not scan.duplicated(RAD).any()
    assert scan.groupby(["bank","radius","condition"]).budget.apply(lambda v:tuple(sorted(v))==GRID).all()
    purity={bank:json.loads((SCAN/bank/"order_audit.json").read_text())["calibration"] for bank in BANKS}
    archive=pd.read_csv(LIB/"graph_variance_weight_20261211/accuracy.csv")
    tuned=read("radius_winners")
    fixed=archive[archive.method.isin(["probcover","pc_calibrated"])].copy()
    fixed["radius"]=np.where(fixed.method.eq("probcover"),.65,fixed.bank.map(purity))
    refs=[fixed,tuned[tuned.method.eq("unit_tuned")]]
    for f in sorted((HERE/"radii").glob("*/native/*.csv")):
        frame=pd.read_csv(f)
        assert frame.provenance.isin(["native 300-epoch","exact archived native membership"]).all()
        assert frame.method.nunique()==1 and frame.method.str.fullmatch("pc_r[0-9]{3}").all()
        frame["radius"]=frame.method.str[-3:].astype(int)/100
        assert frame.test_count.eq(np.where(frame.bank.eq("imagenet50"),2500,10000)).all()
        assert frame.condition.isin(["clean","cifar100n"]).all()
        refs.append(frame)
    plain=unique(pd.concat(refs,ignore_index=True),RAD)
    z=scan.merge(plain,on=RAD+["membership_key"],suffixes=("","_check"),how="left",validate="one_to_one")
    assert z.mlp.count()==len(plain)
    checked=z.one_nn_check.notna()
    np.testing.assert_allclose(z.loc[checked,"one_nn"],z.loc[checked,"one_nn_check"],atol=1e-6)
    plain=z[RAD+FIELDS].copy()
    parts=[tuned[~tuned.method.eq("unit_tuned")],read("radius_product"),read("matched_radius")]
    m=pd.read_csv(HERE/"accuracy.csv")
    m=m[m.method.ne("cross_release")|m.bank.eq("imagenet50")].copy()
    m["radius"]=np.where(m.method.str.endswith("_pc"),.65,np.nan)
    m.loc[m.method.eq("calreg_pc"),"radius"]=m.bank.map(purity)
    m["method"]=m.method.replace({"calreg_pc":"cross_pc","exact_release":"cross_release"})
    parts.append(m)
    # NPC used its own classifier and lacks the native MLP membership hash.
    # It remains an external control in the separate eight-reference view.
    parts.append(archive[archive.method.isin(["maxherding","uherding","released_uherding","typiclust"])].assign(radius=np.nan))
    for folder in ("tuned","sameball"):
        for f in sorted((HERE/folder).glob("*/native/*.csv")):
            w=pd.read_csv(f)
            w["radius"]=w.bank.map({"imagenet50":.85,"byol":.60})
            near=pd.read_csv(f.parent.parent/"nearest"/f.name)
            w=w.merge(near[KEY+["method","membership_key","one_nn"]],on=KEY+["method","membership_key"],validate="one_to_one",how="left")
            assert w.one_nn.notna().all()
            parts.append(w)
    for f in sorted((HERE/"otherball").glob("*/*/native/*.csv")):
        w=pd.read_csv(f)
        tag=f.parents[2].name
        assert tag.startswith("pc_r")
        w["radius"]=int(tag[-3:])/100
        near=pd.read_csv(f.parent.parent/"nearest"/f.name)
        a=w.merge(near[KEY+["method","membership_key","one_nn"]],on=KEY+["method","membership_key"],validate="one_to_one",how="left")
        assert a.one_nn.notna().all() and near.shape[0]==len(GRID)
        start=near.loc[near.budget.eq(100),"membership_key"].item()
        assert start==scan.loc[scan.bank.eq(a.bank.iloc[0])&scan.method.eq(tag)&scan.condition.eq(a.condition.iloc[0])&scan.budget.eq(100),"membership_key"].item()
        parts.append(near.assign(radius=a.radius.iloc[0]).merge(w[KEY+["method","membership_key","mlp"]],on=KEY+["method","membership_key"],how="left",validate="one_to_one"))
    weights=pd.concat(parts,ignore_index=True)
    weights["method"]=weights.method.replace({"shared_tuned":"shared_pc","delegate_tuned":"delegate_pc",
                                              "shared_cal":"shared_pc","delegate_cal":"delegate_pc"})
    weights=unique(weights,ID)
    assert weights.set_index(KEY).index.isin(plain.set_index(KEY).index).all()
    for v in (plain,weights):
        assert v.mlp.dropna().between(0,100).all() and v.one_nn.dropna().between(0,100).all()
    return plain,weights,purity


def rank(plain,purity):
    z=plain[plain.condition.eq("clean")].groupby(["bank","radius"]).agg(
        nn_mean=("one_nn","mean"),mlp_mean=("mlp","mean"),measured=("mlp","count")).reset_index()
    assert len(z)==31 and not z.duplicated(["bank","radius"]).any()
    z["complete"]=z.measured.eq(len(GRID))
    z.loc[~z.complete,"mlp_mean"]=np.nan
    z["paper"]=z.radius.eq(z.bank.map(purity))
    z["grid_complete"]=z.groupby("bank").complete.transform("all")
    for metric in ("nn","mlp"):
        z[metric+"_rank"]=z.groupby("bank")[metric+"_mean"].rank(ascending=False,method="first")
    prior=pd.read_csv(SCAN/"rankings.csv").dropna(subset=["rank"])
    v=z.merge(prior,on=["bank","radius"],validate="one_to_one")
    assert len(v)==31 and v.nn_rank.eq(v["rank"]).all()
    np.testing.assert_allclose(v.nn_mean,v.clean_test_1nn_mean,atol=1e-6)
    return z


def contrast(plain,weights,choice,scheme,metric):
    keep=plain.merge(choice[["bank","radius"]],on=["bank","radius"],validate="many_to_one")
    control=keep[keep[metric].notna()].copy()
    control=control[control.groupby(["bank","condition"])[metric].transform("size").eq(14)]
    control=control[KEY+["radius","membership_key",metric]].rename(columns={"radius":"control_radius","membership_key":"control_key",metric:"control"})
    x=weights[weights[metric].notna()].merge(control,on=KEY,validate="many_to_one")
    x["metric"],x["scheme"]=metric,scheme
    x["kind"]=np.select([x.radius.isna(),x.radius.eq(x.control_radius)],["other","matched"],default="different")
    x["accuracy"]=x[metric]
    same=x.kind.eq("matched")&x.budget.eq(100)
    assert x.loc[same,"membership_key"].eq(x.loc[same,"control_key"]).all()
    # Two archived pure-ball SimCLR fits differ by one test prediction
    # despite identical ordered data. Use a single initial fit for both.
    drift=same & x.accuracy.ne(x.control)
    if drift.any():
        v=x[drift]
        assert scheme=="paper" and metric=="mlp" and v.bank.eq("simclr").all()
        assert v.condition.eq("asym20").all() and v.radius.eq(.5).all()
        assert set(v.method)=={"delegate_pc","shared_pc"} and v.accuracy.eq(21.73).all() and v.control.eq(21.72).all()
        write(v[ID+["control_key","membership_key","accuracy","control"]],HERE/"radius_initial_refits.csv")
        x.loc[drift,"accuracy"]=x.loc[drift,"control"]
    x["pp"]=(x.accuracy-x.control).round(6)
    assert x.loc[same,"pp"].eq(0).all()
    return x[ID+["membership_key","metric","scheme","kind","control_radius","control_key","accuracy","control","pp"]]


def main():
    plain,weights,purity=collect()
    grid=rank(plain,purity)
    comparisons=[]
    for label,select in [("paper",grid.paper),("1NN",grid.nn_rank.eq(1)),("MLP",grid.mlp_rank.eq(1))]:
        chosen=grid[select]
        assert len(chosen)==chosen.bank.nunique()==3
        for metric in ("mlp","one_nn"):
            comparisons.append(contrast(plain,weights,chosen,label,metric))
    all_pairs=pd.concat(comparisons,ignore_index=True)
    assert not all_pairs.duplicated(ID+["metric","scheme"]).any()
    raw=pd.concat([plain.assign(method=REFERENCE),weights],ignore_index=True)
    write(grid,HERE/"radius_grid.csv")
    write(raw,HERE/"radius_scores.csv")
    write(all_pairs,HERE/"radius_comparisons.csv")
    d=all_pairs[all_pairs.budget.isin(GRID)]
    by=["bank","scheme","control_radius","condition","metric","kind","method","radius"]
    summary=d.groupby(by,dropna=False).pp.agg(n="size",wins=lambda s:s.gt(0).sum(),ties=lambda s:s.eq(0).sum(),mean_gain="mean").reset_index()
    write(summary,HERE/"radius_summary.csv")
    main=summary[summary.kind.eq("matched")&summary.scheme.eq("1NN")&summary.metric.eq("mlp")&summary.condition.eq("clean")]
    print(main[["bank","radius","method","wins","n","mean_gain"]].round(3).to_string(index=False))


if __name__=="__main__":main()
