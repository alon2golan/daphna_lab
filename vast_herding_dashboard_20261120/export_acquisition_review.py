"""Build plot-ready, within-annotation comparisons from audited histories."""
from pathlib import Path

import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"matched_research/omega_search/transfer_weight_20261213"
KEY=["bank","condition","budget","seed","annotation_sha256"]
REFS=["maxherding","uherding","probcover","released_uherding"]
EXTRA=["npc_original","weighted_npc_original","typiclust"]
PARENT={"pc":"probcover","max":"maxherding","release":"released_uherding"}
HUMAN="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
GRID=list(range(100,1401,100))


def pilot():
    grid=pd.read_csv(DATA/"radius_grid.csv")
    best=grid[grid.mlp_rank.eq(1)].set_index("bank").radius
    assert best.to_dict()==dict(byol=.65,simclr=.65,imagenet50=.85) and grid.complete.all()
    z=pd.read_csv(DATA/"radius_scores.csv")
    z=z[z.radius.isna()|z.radius.eq(z.bank.map(best))].copy()
    z["method"]=z.method.replace({"plain":"probcover","chance_pc":"adjusted_pc",
                                  "chance_margin":"adjusted_max","released_chance":"adjusted_release"})
    assert not z.duplicated(KEY+["method"]).any()
    z=z.dropna(subset=["mlp"])
    controls=pd.read_csv(DATA.parent/"radius_winners_20261212/plain_mlp.csv")
    archived=controls[KEY+["best_eight","npc_original","weighted_npc_original"]]
    wide=z.pivot(index=KEY,columns="method",values="mlp").reset_index()
    wide=wide.merge(archived,on=KEY,validate="one_to_one",how="left")
    assert len(wide)==406 and wide[REFS+EXTRA+["best_eight"]].notna().all().all()
    wide["best_four"]=wide[REFS].max(axis=1)
    wide["wider"]=wide[["best_four","best_eight"]].max(axis=1)
    # The two NPC baselines follow their own published classifier protocol.
    npc=archived.melt(id_vars=KEY,value_vars=EXTRA[:2],var_name="method",value_name="mlp")
    keep=KEY+["method","mlp","one_nn"]
    raw=pd.concat([z[keep],npc.assign(one_nn=np.nan)],ignore_index=True)
    linked=raw.merge(wide[KEY+REFS+["best_four","wider"]],on=KEY,validate="many_to_one")
    linked["parent"]=linked.method.map(lambda m:m if m in REFS+EXTRA else PARENT[m.rsplit("_",1)[1]])
    for name,g in linked.groupby("parent"):
        linked.loc[g.index,"parent_accuracy"]=g.mlp if name in EXTRA else g[name]
    # Keep even partial trajectories, as long as they share their parent's start.
    cand=linked[~linked.method.isin(REFS+EXTRA)]
    assert cand.loc[cand.budget.eq(100),"parent_accuracy"].eq(cand.loc[cand.budget.eq(100),"mlp"]).all()
    assert cand.groupby(["bank","condition","method"]).budget.min().eq(100).all()
    return linked


def repeats():
    z=pd.read_csv(DATA/"vote_repeats.csv")
    rerun=pd.read_csv(DATA/"rule_pairs.csv")
    rerun=rerun[rerun.seed.isin([1,2])][KEY+REFS[:3]]
    tuned=pd.read_csv(DATA/"radius_repeats.csv")
    correct=tuned[tuned.method.eq("cross_pc")][KEY+["control"]]
    rerun=rerun.merge(correct,on=KEY,how="left",validate="one_to_one")
    img=rerun.bank.eq("imagenet50")
    assert rerun.loc[img,"control"].notna().all()
    rerun.loc[img,"probcover"]=rerun.loc[img,"control"]
    released=pd.read_csv(DATA/"released_seeds.csv")
    base=released[released.method.eq(REFS[3])][KEY+["mlp"]].rename(columns={"mlp":REFS[3]})
    refs=rerun.merge(base,on=KEY,validate="one_to_one")
    assert len(refs)==2*5*14 and refs[REFS].notna().all().all()
    refs["best_four"]=refs[REFS].max(axis=1)
    comp=z[KEY+["parent","method","accuracy","parent_accuracy","best_four_pp"]].rename(columns={"accuracy":"mlp"})
    controls=refs.melt(id_vars=KEY,value_vars=REFS,var_name="method",value_name="mlp")
    raw=pd.concat([comp,controls.assign(parent=controls.method,parent_accuracy=controls.mlp)],ignore_index=True)
    paired=raw.merge(refs[KEY+REFS+["best_four"]],on=KEY,validate="many_to_one")
    assert len(paired)==len(raw)
    for m,g in paired.groupby("parent"):
        assert g.parent_accuracy.eq(g[m]).all()
    cand=paired[paired.best_four_pp.notna()]
    assert cand.best_four_pp.eq((cand.mlp-cand.best_four).round(6)).all()
    return paired.assign(one_nn=np.nan,wider=np.nan)


def confirmation():
    if not (DATA/"validation_means.csv").is_file():return
    scores=pd.read_csv(DATA/"validation_observed.csv")
    assert len(scores)==420 and scores.seed.eq(3).all() and scores.groupby(KEY).size().eq(6).all()
    if (DATA/"followmax_observed.csv").exists():
        extra=pd.read_csv(DATA/"followmax_observed.csv")
        assert len(extra)==70 and extra.method.eq("regret_max").all() and extra.seed.eq(3).all()
        scores=pd.concat([scores,extra[scores.columns]],ignore_index=True)
        assert scores.groupby(KEY).size().eq(7).all()
    panel=scores[scores.method.isin(REFS)].pivot(index=KEY,columns="method",values="mlp")
    assert panel[REFS].notna().all().all()
    panel["best_four"]=panel[REFS].max(axis=1)
    q=scores.merge(panel.reset_index(),on=KEY,validate="many_to_one")
    q["parent"]=q.method.replace({"cross_pc":"probcover","cross_max":"maxherding","regret_max":"maxherding"})
    for name,g in q.groupby("parent"):
        q.loc[g.index,"parent_accuracy"]=g[name]
    bounds=pd.read_csv(DATA/"validation_intervals.csv")
    keys=["bank","condition","seed","method","parent"]
    q=q.merge(bounds[keys+["low_pp","high_pp"]],on=keys,how="left",validate="many_to_one")
    assert q.low_pp.notna().eq(q.method.isin(["cross_max","cross_pc"])).all()
    return q.assign(one_nn=np.nan,wider=np.nan)


def include_diagnostics(df):
    audit=pd.read_csv(DATA/"selection_audit.csv")
    keys=KEY+["method","parent"]
    expected=df.loc[df.seed.gt(0)].set_index(keys).sort_index()
    actual=audit.set_index(keys).sort_index()
    assert expected.index.equals(actual.index) and actual.index.is_unique
    np.testing.assert_allclose(expected.mlp,actual.mlp,rtol=0,atol=1.e-6)
    assert actual.one_nn.between(0,100).all()
    joined=df.merge(audit[keys+["changed","one_nn"]],on=keys,how="left",
                    validate="one_to_one",suffixes=("","_audit"))
    assert joined.one_nn_audit.notna().eq(joined.seed.gt(0)).all()
    joined["one_nn"]=joined.one_nn.fillna(joined.one_nn_audit)
    paired=joined[joined.method.isin(["cross_pc","cross_max"]) & joined.seed.gt(0)]
    assert paired.changed.between(0,paired.budget-100).all()
    assert paired.changed.eq(0).eq(paired.budget.eq(100)).all()
    return joined


def export():
    df=pd.concat([pilot(),repeats(),confirmation()],ignore_index=True)
    assert df.loc[df.condition.eq("cifar100n"),"annotation_sha256"].eq(HUMAN).all()
    assert df.groupby(["bank","condition","seed"]).annotation_sha256.nunique().eq(1).all()
    assert df.mlp.between(0,100).all() and df.budget.isin(GRID).all()
    assert not df.duplicated(KEY+["method"]).any()
    df["parent_pp"]=(df.mlp-df.parent_accuracy).round(6)
    df["best_four_pp"]=(df.mlp-df.best_four).round(6)
    df["wider_pp"]=(df.mlp-df.wider).round(6)
    assert df.loc[df.budget.eq(100),"parent_pp"].eq(0).all()
    assert df.loc[df.seed.eq(0),"wider"].ge(df.loc[df.seed.eq(0),"best_four"]).all()
    fields=KEY+["method","parent","mlp","one_nn","parent_pp","best_four_pp","wider_pp"]
    if "low_pp" in df:
        fields+=["low_pp","high_pp"]
        x=df[df.seed.gt(0)&df.method.isin(["cross_pc","cross_max"])]
        keys=["bank","condition","method","budget"]
        z=x.groupby(keys)[["mlp","parent_pp","best_four_pp"]].mean().sort_index()
        expected=pd.read_csv(DATA/"validation_means.csv").set_index(keys).sort_index()
        assert z.index.equals(expected.index) and len(z)==140
        for k in ("parent_pp","best_four_pp"):
            np.testing.assert_allclose(z[k],expected[k],atol=1.e-6)
    df=include_diagnostics(df)
    fields+=["changed"]
    dest=HERE/"acquisition_review.csv"
    df[fields].sort_values(["bank","condition","seed","method","budget"]).to_csv(
        dest,index=False,float_format="%.6f")
    print(len(df),"paired results in",dest.name)


if __name__=="__main__":export()
