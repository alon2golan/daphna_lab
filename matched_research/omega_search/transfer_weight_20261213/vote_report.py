"""One acquisition weight at a time against matched controls and the strongest references."""
import json
import numpy as np
import pandas as pd

from report import HERE,LIB,KEY,GRID,SCREEN,HUMAN,write

BASE=HERE/"votes"
GROUPS=("vote","multiclass","opportunity","rivals","committee","quadratic")
TASKS=[tuple(row.split()) for g in GROUPS for row in (HERE/(g+".txt")).read_text().splitlines()]
assert len(TASKS)==len(set(TASKS))
FAMILY={"conditional":"Conditional regret","pairvote":"Pair disagreement","total":"Total disagreement",
        "regret":"Prototype regret","either":"Adjusted Gini","cross":"Shared prototype regret",
        "joint":"Shared adjusted margin","standard":"Ordinary Gini","rest":"Leader versus rest",
        "allgini":"Multiclass excess Gini","adjusted":"Adjusted margin",
        "rawrest":"Leader versus rest without adjustment","duel":"Leader versus runner-up",
        "crossfit":"Separate classifier draws","meanrest":"Pooled leader probability",
        "meanmargin":"Pooled margin",
        "brier":"Brier regret","distinct":"Distinct-neighbor Brier regret",
        "hit":"Adjusted margin × hit probability","miss":"Adjusted margin × miss probability"}
PARENT={"pc":"probcover","max":"maxherding","release":"released_uherding"}
PANELS=["maxherding","uherding","probcover","released_uherding"]
ID=KEY+["method"]


def verify_counts(entry):
    assert entry["batch"]==100 and 1<=entry["improvable"]<=entry["remaining"]
    assert 1<=entry["mean_count"]<=entry["remaining"]
    assert 0<=entry["mean_miss"]<=1 and 0<=entry["mean_adjusted"]<=1


def verify_second(entry,bank,case,arm,b,first):
    if arm.split("_")[0] not in ("meanmargin","meanrest","crossfit"):return
    assert entry["two_fits"] and entry["holdout_size"]==b//5 and entry["second_seed"]==0
    assert entry["first_holdout"]!=entry["second_holdout"] and entry["second_temperature"]>0
    assert len(entry["second_predictions"])==64
    if b==100:
        keys=["first_holdout","second_holdout","second_predictions","second_temperature"]
        values=tuple(entry[k] for k in keys)
        assert first.setdefault((bank,case,arm.split("_")[1],"second"),values)==values


def read():
    # Existing full-pool total disagreement arms already used the right graphs,
    # except for ImageNet50 ProbCover which is measured again at 0.85.
    old=pd.read_csv(LIB/"prototype_regret_20261212/accuracy.csv")
    old=old[old.method.isin(["total_pc","total_max"])&old.condition.isin(["clean","cifar100n"])]
    columns=ID+["membership_key","test_count","mlp","one_nn"]
    parts=[old[~(old.bank.eq("imagenet50")&old.method.eq("total_pc"))][columns]]
    first={}
    for bank,c,arm in TASKS:
        stem=f"{c}_{arm}"
        root=BASE/bank
        path=root/"nearest"/(stem+".csv")
        if not path.exists():continue
        q=pd.read_csv(path)
        assert q.method.eq(arm).all() and q.bank.eq(bank).all() and q.condition.eq(c).all()
        assert tuple(sorted(q.budget))==GRID and q.seed.eq(0).all()
        if arm.endswith("_release"):
            cert=root/"certificates"/(stem+".json")
            if not cert.exists():continue
            doc=json.loads(cert.read_text())
            assert not doc["full_archived_order_equal"] and doc["method"]==arm
            assert doc["annotation_sha256"]==q.annotation_sha256.unique().item()
            logs=doc["rounds"]
            assert len(logs)==14 and logs[0]["shared_released_start"]
            for i,r in enumerate(logs[1:],1):
                assert r["formula"]==arm.split("_")[0] and r["input"]==100*i
                assert r["neighbors"]=="full eligible" and not r["fallback"]
                assert r["native_margin_sha256"]!=r["effective_weight_sha256"]
                assert r["candidate_count"]>100 and 0<r["bandwidth"]<2
                verify_second(r,bank,c,arm,100*i,first)
                if r["formula"] in ("hit","miss"):
                    verify_counts(r)
                    assert r["remaining"]==r["candidate_count"]
            keys=["candidate_sha256","native_margin_sha256","probe_sha256","temperature","bandwidth"]
            signature=tuple(logs[1][k] for k in keys)
            assert first.setdefault((bank,c),signature)==signature
            if "vote_sha256" in logs[1]:
                assert first.setdefault((bank,c,"votes"),logs[1]["vote_sha256"])==logs[1]["vote_sha256"]
            else:
                assert arm.split("_")[0] in ("standard","rest","allgini","hit","miss","rawrest","duel","meanrest","meanmargin","crossfit")
        else:
            for b in GRID[1:]:
                rec=json.loads((root/"rounds"/c/arm/f"{b-100:04d}.json").read_text())
                assert rec["membership_key"]==q.loc[q.budget.eq(b),"membership_key"].item()
                assert rec["annotation_sha256"]==q.annotation_sha256.unique().item()
                assert not rec["fallback"] and rec["fallbacks_so_far"]==0
                assert len(set(rec["selected_global"]))==100
                verify_second(rec,bank,c,arm,b-100,first)
                if arm.split("_")[0] in ("hit","miss","adjusted"):
                    verify_counts(rec)
        fits=root/"native"/(stem+".csv")
        if fits.exists():
            native=pd.read_csv(fits)
            assert native.provenance.isin(["native 300-epoch","exact archived native membership"]).all()
            keys=ID+["membership_key","test_count"]
            q=q.merge(native[keys+["mlp"]],how="left",on=keys,validate="one_to_one")
            assert q.mlp.count()==len(native)
        else:q["mlp"]=np.nan
        parts.append(q[columns])
    d=pd.concat(parts,ignore_index=True)
    assert d[d.condition.eq("cifar100n")].annotation_sha256.eq(HUMAN).all()
    assert not d.duplicated(ID).any() and d.test_count.eq(np.where(d.bank.eq("imagenet50"),2500,10000)).all()
    d["radius"]=np.where(d.method.str.endswith("_pc"),np.where(d.bank.eq("imagenet50"),.85,.65),np.nan)
    return d


def panel(raw,grid):
    best=grid[grid.mlp_rank.eq(1)][["bank","radius"]]
    assert best.set_index("bank").radius.to_dict()=={"byol":.65,"simclr":.65,"imagenet50":.85}
    assert grid.complete.all() and len(grid)==31
    plain=raw[raw.method.eq("plain")].merge(best,on=["bank","radius"],validate="many_to_one")
    baseline=raw[raw.method.isin(["maxherding","uherding","released_uherding"])]
    refs=pd.concat([baseline,plain.assign(method="probcover")],ignore_index=True)
    weights=raw[raw.condition.isin(["clean","cifar100n"])].copy()
    repeat=weights.bank.eq("imagenet50")&weights.condition.eq("clean")
    weights.loc[repeat,"method"]=weights.loc[repeat,"method"].replace(
        {"chance_margin":"adjusted_max","released_chance":"adjusted_release"})
    weights=weights[weights.method.isin([f+"_"+k for f in FAMILY for k in PARENT])]
    weights=weights.merge(best.rename(columns={"radius":"chosen"}),on="bank",validate="many_to_one")
    weights=weights[weights.radius.isna()|weights.radius.eq(weights.chosen)].copy()
    weights["family"]=weights.method.str.split("_").str[0]
    weights["kernel"]=weights.method.str.split("_").str[1]
    weights["parent"]=weights.kernel.map(PARENT)
    assert weights.parent.notna().all()
    keys=KEY+["parent"]
    x=weights.merge(refs[ID+["membership_key","one_nn","mlp"]].rename(columns={"method":"parent","membership_key":"parent_key",
                    "mlp":"parent_accuracy","one_nn":"parent_nn"}),on=keys,how="left",validate="many_to_one")
    assert x.parent_key.notna().all() and x.parent_key.eq(x.membership_key).eq(x.budget.eq(100)).all()
    assert x.loc[x.budget.eq(100),"one_nn"].eq(x.loc[x.budget.eq(100),"parent_nn"]).all()
    x=x[x.mlp.notna()].copy()
    assert x.parent_accuracy.notna().all()
    x["accuracy"]=x.mlp
    x["parent_pp"]=(x.mlp-x.parent_accuracy).round(6)
    assert x[x.budget.eq(100)].parent_pp.eq(0).all()
    controls=refs.pivot(index=KEY,columns="method",values="mlp")[PANELS]
    controls["best_three"]=controls[PANELS[:3]].max(axis=1,skipna=False)
    controls["best_four"]=controls[PANELS].max(axis=1,skipna=False)
    major=pd.read_csv(LIB/"radius_winners_20261212/plain_mlp.csv")[KEY+["best_eight"]]
    x=x.merge(controls.reset_index(),on=KEY,how="left",validate="many_to_one").merge(major,on=KEY,how="left",validate="many_to_one")
    x["best_eight"]=x[["best_eight","best_four"]].max(axis=1,skipna=False)
    assert x.best_four.notna().all()
    for field in ("best_three","best_four","best_eight"):
        x[field+"_pp"]=(x.mlp-x[field]).round(6)
    x["full_u"]=x.uherding.where(x.kernel.eq("max"))
    for family in ("regret","total","either","adjusted","rest","meanmargin","meanrest","brier"):
        ref={"either":"gini","rest":"leader"}.get(family,family)
        values=x[x.family.eq(family)][keys+["accuracy"]].rename(columns={"accuracy":ref})
        x=x.merge(values,on=keys,how="left",validate="many_to_one")
        x[ref+"_pp"]=(x.accuracy-x[ref]).round(6)
    write(x.sort_values(["bank","condition","method","budget"]),HERE/"vote_pairs.csv")
    return x


def screen(data):
    rows=[]
    for (bank,c,method),g in data.groupby(["bank","condition","method"]):
        t=g[g.budget.isin(SCREEN)]
        if tuple(sorted(t.budget))!=SCREEN:continue
        def passed(pp):
            return pp.gt(0).sum()>=3 and pp.mean()>=.5-1.e-8
        promote=t.parent_pp.mean()>0 and (passed(t.parent_pp) or passed(t.best_three_pp))
        rows.append(dict(bank=bank,condition=c,method=method,parent=t.parent.iat[0],
                    parent_wins=t.parent_pp.gt(0).sum(),parent_pp=t.parent_pp.mean(),
                    best_three_wins=t.best_three_pp.gt(0).sum(),best_three_pp=t.best_three_pp.mean(),
                    best_four_wins=t.best_four_pp.gt(0).sum(),best_four_pp=t.best_four_pp.mean(),
                    advance=bool(promote),trial=(bank,c,method) in TASKS,measured=len(g)))
    result=pd.DataFrame(rows)
    write(result,HERE/"vote_screen.csv")
    return result


def main():
    raw=pd.read_csv(HERE/"radius_scores.csv")
    grid=pd.read_csv(HERE/"radius_grid.csv")
    x=panel(raw,grid)
    return x,screen(x)


if __name__=="__main__":
    x,g=main()
    print(g[g.trial & g.condition.eq("clean")].round(2).to_string(index=False))
