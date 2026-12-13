"""Pair the fresh candidate streams with the same acquisition and evaluation seeds."""
import numpy as np
import pandas as pd
from report import HERE,KEY,GRID,HUMAN,write

BASE="released_uherding"
FIELDS=["accuracy","parent_accuracy","best_three","best_four","released_uherding"]
ROWS=KEY+["method","family","parent","radius"]


def fresh():
    paths=sorted(HERE.glob("releasecheck/*/*/*/*/current.csv"))
    if not paths:return
    dfs=[]
    for f in paths:
        seed,m,b,c=f.relative_to(HERE/"releasecheck").parts[:4]
        x=pd.read_csv(f)
        assert x.method.eq(m).all() and x.bank.eq(b).all() and x.condition.eq(c).all()
        assert x.seed.eq(int(seed)).all() and int(seed) in (1,2)
        if c=="cifar100n":assert x.annotation_sha256.eq(HUMAN).all()
        assert tuple(x.budget)==GRID[:len(x)] and x.device.nunique()==1
        assert x.test_count.eq(2500 if b=="imagenet50" else 10000).all()
        assert x.bandwidth.gt(0).all() and x.temperature.gt(0).all()
        assert x.mlp.between(0,100).all() and x.annotation_sha256.nunique()==1
        for col in ("prediction_sha256","candidate_sha256","membership_key","native_margin","weight","probe"):
            arr=x[col].iloc[1:] if col in ("native_margin","weight","probe") else x[col]
            assert arr.empty or arr.astype(str).str.fullmatch("[0-9a-f]{64}").all()
        active=x[x.budget>100]
        assert active.native_margin.eq(active.weight).eq(m==BASE).all()
        dfs.append(x)
    d=pd.concat(dfs,ignore_index=True)
    assert not d.duplicated(KEY+["method"]).any()
    base=d[d.method.eq(BASE)]
    cold=base[base.budget.eq(100)]
    for _,g in cold.groupby(["bank","condition"]):
        assert g.candidate_sha256.nunique()==g.seed.nunique()==g.membership_key.nunique()
    for _,g in cold.groupby(["bank","seed"]):
        assert g.candidate_sha256.nunique()==1
    archive=pd.read_csv(HERE/"radius_scores.csv")
    start=cold.merge(archive[archive.method.eq(BASE)],on=["bank","condition","annotation_sha256","budget"],suffixes=("","_old"),validate="many_to_one")
    assert len(start)==len(cold) and start.membership_key.ne(start.membership_key_old).all()
    matched=d[d.method.ne(BASE)].merge(base,on=KEY,suffixes=("","_orig"),validate="many_to_one")
    assert matched.membership_key.eq(matched.membership_key_orig).eq(matched.budget.eq(100)).all()
    for b,columns in [(100,["candidate_sha256","prediction_sha256","mlp"]),
                      (200,["candidate_sha256","probe","native_margin","temperature","bandwidth"])]:
        g=matched[matched.budget.eq(b)]
        for col in columns:
            assert g[col].eq(g[col+"_orig"]).all(),(b,col)
    write(d,HERE/"released_seeds.csv")
    return d


def max_repeat():
    paths=sorted(HERE.glob("maxrepeat/*/*/*/current.csv"))
    parts=[]
    for f in paths:
        seed,bank,case=f.relative_to(HERE/"maxrepeat").parts[:3]
        v=pd.read_csv(f)
        assert v.bank.eq(bank).all() and v.seed.eq(int(seed)).all() and int(seed) in (1,2)
        assert v.condition.eq(case).all() and v.method.eq("cross_max").all()
        assert v.previous.eq(v.budget.isin([100,300,700,1100])).all()
        assert v.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
        assert tuple(v.budget)==GRID[:len(v)] and v.mlp.between(0,100).all()
        if case=="cifar100n":assert v.annotation_sha256.eq(HUMAN).all()
        archived=pd.read_csv(HERE/"replicas"/seed/bank/case/"current.csv")
        g=archived[archived.method.eq("cross_max")].rename(columns={"eval_seed":"seed"})
        matching=KEY+["membership_key","prediction_sha256","mlp"]
        assert len(v.merge(g,on=matching,validate="one_to_one"))==v.previous.sum()
        original=pd.read_csv(HERE/"geometry"/seed/bank/case/"current.csv")
        parent=original[original.method.eq("maxherding")]
        t=v.merge(parent[matching],on=KEY,suffixes=("","_parent"),validate="one_to_one")
        assert len(t)==len(v) and t.membership_key.eq(t.membership_key_parent).eq(t.budget.eq(100)).all()
        assert t[t.budget.eq(100)].eval("prediction_sha256==prediction_sha256_parent").all()
        # The raw replay stores 100 * mean(correct), while rule_pairs serializes
        # six decimal places. Recover integer test counts before matching them.
        for label in ("mlp","mlp_parent"):
            counts=t[label]*t.test_count/100
            np.testing.assert_allclose(counts,counts.round(),atol=1.e-8,rtol=0.)
            t[label]=(100*counts.round()/t.test_count).round(6)
        parts.append(t.assign(parent="maxherding",radius=np.nan,accuracy=t.mlp,parent_accuracy=t.mlp_parent))
    return pd.concat(parts,ignore_index=True) if parts else None


def main():
    d=fresh()
    if d is None:return
    base=d[d.method.eq(BASE)][KEY+["mlp"]].rename(columns={"mlp":BASE})
    refs=pd.read_csv(HERE/"rule_pairs.csv")
    refs=refs[refs.seed.isin([1,2])]
    plain=pd.read_csv(HERE/"radius_repeats.csv")
    in50=plain[plain.bank.eq("imagenet50")&plain.method.eq("cross_pc")][KEY+["control"]]
    panel=refs[KEY+["maxherding","uherding","probcover"]].merge(in50,on=KEY,how="left",validate="one_to_one")
    img=panel.bank.eq("imagenet50")
    panel.loc[img,"probcover"]=panel.loc[img,"control"]
    panel=panel.merge(base,on=KEY,how="inner",validate="one_to_one").dropna(subset=["probcover"])
    panel["best_three"]=panel[["maxherding","uherding","probcover"]].max(axis=1,skipna=False)
    panel["best_four"]=panel[["best_three",BASE]].max(axis=1,skipna=False)
    pc=plain[plain.method.ne("pc_r090")].copy()
    pc["parent"]="probcover"
    pc["parent_accuracy"]=pc.control
    human=refs[refs.condition.eq("cifar100n")&refs.method.eq("cross_pc")].assign(radius=.65)
    margin=refs[refs.method.eq("chance_margin")&refs.bank.eq("imagenet50")].copy()
    assert margin.parent.eq("uherding").all() and margin.parent_accuracy.eq(margin.uherding).all()
    margin=margin.assign(method="adjusted_max",radius=np.nan,parent="maxherding",parent_accuracy=margin.maxherding)
    from ablation_report import complete
    h=pd.concat([pc,human,margin,max_repeat(),complete()],ignore_index=True)
    variants=d[d.method.ne(BASE)].merge(base,on=KEY,validate="many_to_one")
    variants=variants.assign(parent=BASE,radius=np.nan,accuracy=variants.mlp,parent_accuracy=variants[BASE])
    chosen=pd.concat([t[KEY+["method","parent","radius","accuracy","parent_accuracy"]] for t in [h,variants]],ignore_index=True)
    x=chosen.merge(panel,on=KEY,validate="many_to_one")
    if x.empty:return
    assert not x.duplicated(KEY+["method"]).any()
    assert x.loc[x.budget.eq(100)].eval("accuracy==parent_accuracy").all()
    for name,g in x.groupby("parent"):
        assert g.parent_accuracy.eq(g[name]).all()
    x["family"]=x.method.str.split("_").str[0]
    selected=x[ROWS+FIELDS].copy()
    selected["full_u"]=x.uherding.where(x.parent.eq("maxherding"))
    g=selected.groupby([k for k in ROWS if k!="seed"],dropna=False)
    means=g[FIELDS+["full_u"]].mean()[g.seed.nunique().eq(2)].reset_index()
    for t in (selected,means):
        for f in FIELDS[1:]:
            t[f.replace("_accuracy","")+"_pp"]=(t.accuracy-t[f]).round(6)
    write(selected,HERE/"vote_repeats.csv")
    write(means,HERE/"vote_repeats_mean.csv")


if __name__=="__main__":main()
