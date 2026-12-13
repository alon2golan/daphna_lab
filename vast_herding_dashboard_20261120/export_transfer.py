"""Compact, measured-only data for the cross-parent comparison."""
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"matched_research/omega_search/transfer_weight_20261213"
CORE=["maxherding","uherding","probcover"]


def export():
    frame=pd.read_csv(DATA/"paired.csv")
    methods=["cross","regret","rawjoint","joint","sharedgini","either","direct","own","blend","evidence","affinity"]
    x=frame[frame.family.isin(methods) & frame.metric.eq("mlp")].copy()
    x["study"]="Original"
    x["best_four"]=x[CORE+["released_uherding"]].max(axis=1,skipna=False)
    keys=["bank","condition","budget","seed","annotation_sha256","parent","test_count"]
    control=x.loc[x.family.eq("either"),keys+["accuracy"]].rename(columns={"accuracy":"gini"})
    x=x.merge(control,on=keys,how="left",validate="many_to_one")
    x.loc[~x.family.isin(["evidence","affinity","sharedgini"]),"gini"]=float("nan")
    x["full_u"]=x.uherding.where(x.parent.eq("maxherding"))
    assert x.loc[x.budget.eq(100)&x.gini.notna()].eval("accuracy==gini").all()
    parts=[x]
    for file,study in [("rule_pilot","Pilot"),("rule_pairs",None),("rule_means","All seeds"),("rule_new","Additional")]:
        path=DATA/(file+".csv")
        if not path.exists():continue
        q=pd.read_csv(path)
        if q.empty:continue
        q["study"]=study if study else "Rule "+q.seed.astype(str)
        assert ((q.method.eq("cross_pc")&q.parent.eq("probcover"))|
                (q.method.eq("chance_margin")&q.parent.eq("uherding"))).all()
        parts.append(q.assign(family="rule"))
    if (DATA/"encoder_pairs.csv").exists():
        extra=pd.read_csv(DATA/"encoder_pairs.csv").dropna(subset=["mlp"])
        parts.append(extra.assign(accuracy=extra.mlp,family="cross",study="Original"))
    if (DATA/"fresh_pairs.csv").exists():
        current=pd.read_csv(DATA/"fresh_pairs.csv")
        current["family"]=current.method.str.split("_").str[0]
        current["study"]="Refit "+current.eval_seed.astype(str)
        parts.append(current)
    if (DATA/"replica_pairs.csv").exists():
        runs=pd.read_csv(DATA/"replica_pairs.csv")
        assert runs.seed.isin([0,1,2]).all()
        runs["study"]="Repeat "+runs.seed.astype(str)
        parts.append(runs.assign(family="cross"))
        means=pd.read_csv(DATA/"replica_means.csv")
        if not means.empty:
            parts.append(means.assign(family="cross",study="Repeat mean"))
    if (DATA/"radius_pairs.csv").exists():
        radius=pd.read_csv(DATA/"radius_pairs.csv")
        radius=radius[~radius.origin.eq("Original")].copy()
        parts.append(radius.assign(family="cross",parent="probcover",study=radius.origin))
    # Keep fresh, re-selected orders separate from pilot scores and MLP-only refits.
    if (DATA/"vote_pairs.csv").is_file():
        pilot=pd.read_csv(DATA/"vote_pairs.csv")
        pilot.loc[pilot.family.eq("either"),"gini"]=float("nan")
        pilot.loc[~pilot.family.isin(["miss","hit"]),"adjusted"]=float("nan")
        pilot.loc[~pilot.family.isin(["rawrest","duel"]),"leader"]=float("nan")
        for k in ("meanrest","meanmargin"):
            pilot.loc[~pilot.family.eq("crossfit"),k]=float("nan")
        pilot.loc[~pilot.family.eq("distinct"),"brier"]=float("nan")
        pilot.loc[~pilot.family.isin(["brier","distinct"]),"regret"]=float("nan")
        parts.append(pilot.assign(study="Tuned"))
    if (DATA/"vote_repeats.csv").is_file():
        fresh=pd.read_csv(DATA/"vote_repeats.csv")
        assert fresh.seed.isin([1,2]).all()
        parts.append(fresh.assign(study="Fresh "+fresh.seed.astype(str)))
        mean=pd.read_csv(DATA/"vote_repeats_mean.csv")
        if len(mean):parts.append(mean.assign(study="Fresh mean"))
    d=pd.concat(parts,ignore_index=True)
    current=d.study.eq("Tuned")|d.study.str.startswith("Fresh")
    d.loc[~d.study.isin(["Purity","Test-tuned"]) & ~current & d.parent.eq("probcover"),"radius"]=.65
    d.loc[~current,"released_uherding"]=float("nan")
    fields=["family","parent","bank","condition","budget","study","radius","accuracy","parent_accuracy","best_three","best_four","best_eight","gini","full_u","released_uherding","adjusted","leader","meanrest","meanmargin","brier","regret"]
    assert not d.duplicated(fields[:6]).any()
    assert d.accuracy.between(0,100).all() and d.parent_accuracy.between(0,100).all()
    assert d[d.budget==100].eval("accuracy == parent_accuracy").all()
    assert d[~d.study.str.startswith(("Repeat","Fresh")) & d.family.ne("rule")].seed.eq(0).all()
    assert d.best_three.dropna().between(0,100).all()
    assert d.loc[d.best_three.notna() & d.parent.isin(CORE)].eval("best_three >= parent_accuracy").all()
    d[fields].sort_values(fields[:6]).to_csv(HERE/"dec13_transfer.csv",index=False,float_format="%.6f")
    ranks=pd.read_csv(DATA/"radius_grid.csv")
    sensitivity=pd.read_csv(DATA/"radius_sensitivity.csv")
    assert (sensitivity.mlp-sensitivity.control).round(6).eq(sensitivity.pp).all()
    groups=sensitivity.groupby(["bank","radius","method"])
    assert groups.size().eq(14).all() and groups.budget.nunique().eq(14).all()
    changes=groups.pp.agg(gain="mean",wins=lambda d:d.gt(0).sum()).unstack("method")
    changes.columns=[f"{stat}_{method}" for stat,method in changes.columns]
    ranks=ranks.merge(changes.reset_index(),on=["bank","radius"],how="left",validate="one_to_one")
    pairs=pd.read_csv(DATA/"radius_comparisons.csv")
    cols=["scheme","kind","metric","bank","condition","budget","method","radius","control_radius","control","accuracy","pp"]
    assert not pairs.duplicated(cols[:8]).any()
    assert pairs[pairs.kind.eq("matched")&pairs.budget.eq(100)].pp.eq(0).all()
    ranks.to_csv(HERE/"dec13_radius_grid.csv",index=False,float_format="%.6f")
    pairs[cols].to_csv(HERE/"dec13_radius_pairs.csv",index=False,float_format="%.6f")
    if (DATA/"radius_repeats.csv").exists():
        repeat=pd.read_csv(DATA/"radius_repeats.csv")
        assert repeat.seed.isin([1,2]).all() and repeat.condition.eq("clean").all()
        repeat["control_radius"]=repeat.radius.where(repeat.method.ne("pc_r090"),.85)
        assert not repeat.duplicated(["bank","method","seed","budget"]).any()
        if (DATA/"vote_repeats.csv").exists():
            matches=pd.read_csv(DATA/"vote_repeats.csv")
            keys=["bank","condition","budget","seed","method","annotation_sha256"]
            repeat=repeat.merge(matches[keys+["best_four_pp"]],on=keys,how="left",validate="one_to_one")
            assert repeat.best_four_pp.dropna().le(repeat.vs_best_full.loc[repeat.best_four_pp.notna()]).all()
        repeat.to_csv(HERE/"dec13_radius_repeats.csv",index=False,float_format="%.6f")


if __name__=="__main__":export()
