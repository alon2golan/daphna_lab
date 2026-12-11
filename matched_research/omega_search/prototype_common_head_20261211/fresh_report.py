"""Check the two-herding family on changed observations and its true policy histories."""
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent
STUDIES=ROOT.parent
MAX=STUDIES/"prototype_maxherding_20261211/confirmation"
PAPER=STUDIES/"prototype_paper_controls_20261211"
KEY=["bank","draw","condition","budget","seed","annotation_sha256"]
CHECK=[200,400,800,1400]


def report():
    fresh=pd.read_csv(PAPER/"fresh_common_heads.csv")
    native=pd.read_csv(PAPER/"fresh_accuracy.csv")
    max_rows=pd.concat([pd.read_csv(p) for p in MAX.glob("20*/*/readouts.csv")]).assign(method="maxherding")
    raw=pd.concat([fresh,max_rows],ignore_index=True)
    assert not raw.duplicated(KEY+["method"]).any()
    primary=pd.read_csv(MAX/"paired.csv")
    graph=pd.read_csv(STUDIES/"prototype_diffusion_control_20261211/paired.csv")
    ceiling=graph[graph.draw.gt(100)&graph.reference.eq("best_including_diffusion")].set_index(KEY)
    available=pd.read_csv(MAX/"availability.csv")
    flag="all_full_native_panel" if "all_full_native_panel" in available else "all_declared_native"
    flags=available[["bank","draw","condition",flag]].rename(columns={flag:"all_declared_native"})
    ceiling=ceiling.reset_index().merge(flags,on=["bank","draw","condition"],validate="many_to_one").set_index(KEY)
    assert ceiling.index.is_unique
    parts=[]
    for method in ("maxherding","uherding","released_uherding"):
        arm=raw[raw.method.eq(method)].set_index(KEY).sort_index()
        if arm.empty:continue
        # Exact original MLP on this method's own freshly acquired observations.
        if method=="maxherding":
            q=primary[primary.reference.eq("maxherding")].set_index(KEY)
            direct=arm[["local"]].join(q.reference_accuracy,how="inner")
        else:
            q=native[native.method.eq(method)].set_index(KEY)
            direct=arm[["local","membership_key"]].join(q[["membership_key","mlp"]],rsuffix="_fit",how="inner")
            assert (direct.membership_key==direct.membership_key_fit).all()
            direct=direct.rename(columns={"mlp":"reference_accuracy"})
        parts.append(direct[["local","reference_accuracy"]].assign(candidate=method+"_local",reference=method+"_native",
                                                                    winning_reference=method+"_native"))
        parts.append(arm[["local","global"]].rename(columns={"global":"reference_accuracy"}).assign(
            candidate=method+"_local",reference="global",winning_reference="global"))
    pivot=raw.pivot(index=KEY,columns="method",values="local")
    if {"maxherding","uherding"}<=set(pivot):
        pivot["min_two_herding"]=pivot[["maxherding","uherding"]].min(axis=1,skipna=False)
    for method in pivot:
        candidates=pivot[[method]].dropna().rename(columns={method:"local"})
        checked=candidates.join(ceiling[["reference_accuracy","winning_reference","all_declared_native"]],how="inner")
        checked=checked[checked.all_declared_native]
        parts.append(checked[["local","reference_accuracy","winning_reference"]].assign(candidate=method+"_local",
                                                                                       reference="best_including_diffusion"))
    result=pd.concat(parts).reset_index().rename(columns={"local":"candidate_accuracy"})
    result["delta_pp"]=(result.candidate_accuracy-result.reference_accuracy).round(6)
    result=result[result.budget.isin(CHECK)|result.reference.eq("global")]
    dest=ROOT/"confirmation";dest.mkdir(exist_ok=True)
    result.to_csv(dest/"paired.csv",index=False,float_format="%.6f")
    sumrows=result.groupby(["bank","draw","candidate","reference","condition"]).delta_pp.agg(
        budgets="size",wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp="mean").reset_index()
    sumrows.to_csv(dest/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    report()
