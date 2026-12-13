"""Compare coverage plug-ins, preserving the distinction between a parent and the strongest reference."""
import json
import sys
import numpy as np
import pandas as pd

from tasks import HERE, BANKS, GRID, SCREEN, FAMILIES
LIB = HERE.parent
sys.path.insert(0, str(LIB))
from paired_acquisition_scores import KEY, CORE, PAPERS, write

STUDIES = {
    "co_coverage": ["rawjoint_max","rawjoint_pc","joint_max","cross_max","cross_pc"],
    "prototype_regret": ["regret_max","regret_pc"],
    "coverage_margin": ["joint_pc","chance_pc","margin_pc","released_chance"],
    "chance_margin": ["chance_margin"],
    "two_draws": ["either_max","either_release"],
}
ID = KEY + ["method"]
MATCH = ID + ["membership_key","test_count"]
HUMAN = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
FAMILY = (*FAMILIES,"either","sharedgini","direct","own","blend","evidence","affinity")
PAIR_RELEASE = {"evidence_release","affinity_release","either_release"}
ALLOWED = PAIR_RELEASE | {"calreg_pc","cross_release","exact_release","blend_release"} | {m for arms in STUDIES.values() for m in arms} | {f"{f}_{p}" for f in FAMILY for p in ("pc","max")}


def read_scores():
    prior = []
    for study,methods in STUDIES.items():
        data = pd.read_csv(LIB/(study+"_20261212")/"accuracy.csv")
        prior.append(data.loc[data.method.isin(methods) & data.condition.isin(["clean","cifar100n"]), MATCH+["mlp","one_nn"]])
    archive = pd.concat(prior,ignore_index=True)
    assert not archive.duplicated(ID).any()
    incoming = sorted(HERE.glob("*/nearest/*.csv"))
    if not incoming:
        return archive
    x = pd.concat([pd.read_csv(p) for p in incoming])
    fits = sorted(HERE.glob("*/native/*.csv"))
    if fits:
        native = pd.concat([pd.read_csv(p) for p in fits])
        assert native.provenance.isin(["native 300-epoch","exact archived native membership"]).all()
        x = x.merge(native[MATCH+["mlp"]],on=MATCH,how="left",validate="one_to_one")
        assert len(native)==x.mlp.count()
    else:
        x["mlp"]=np.nan
    # Keep the two early adaptive-kernel runs for diagnosis only. Their
    # similarity matrix lost the ordering of neighbors at narrow bandwidths.
    quarantine=x.method.eq("cross_release") & x.bank.ne("imagenet50")
    if quarantine.any():
        write(x[quarantine],HERE/"excluded_rbf_neighbors.csv")
        x=x[~quarantine].copy()
    all_rows = pd.concat([archive,x],ignore_index=True)
    all_rows[["one_nn","mlp"]]=all_rows[["one_nn","mlp"]].round(6)
    group = all_rows.groupby(ID)
    assert all_rows.membership_key.str.fullmatch("[a-f0-9]{64}").all()
    for k in ("membership_key","test_count","one_nn","mlp"):
        assert not group[k].nunique().gt(1).any(),f"Conflicting {k} across archives"
    return group.first().reset_index()


def validate(d,ref):
    assert d.method.isin(ALLOWED).all() and not d.duplicated(ID).any()
    assert d.bank.isin(BANKS).all() and d.seed.eq(0).all()
    assert d.test_count.eq(np.where(d.bank=="imagenet50",2500,10000)).all()
    assert d[d.condition.eq("cifar100n")].annotation_sha256.eq(HUMAN).all()
    assert not ((d.bank=="imagenet50") & d.condition.eq("cifar100n")).any()
    assert d.one_nn.between(0,100).all() and d.mlp.dropna().between(0,100).all()
    assert d.groupby(["bank","method","condition"]).budget.apply(lambda z:tuple(sorted(z))==GRID).all()
    assert d.set_index(KEY).index.isin(ref.set_index(KEY).index).all()
    d["parent"] = np.select([d.method.eq("calreg_pc"),d.method.str.endswith("_pc"),
                             d.method.str.endswith("_release") | d.method.eq("released_chance")],
                            ["pc_calibrated","probcover","released_uherding"],default="maxherding")
    assert not ref.duplicated(ID).any()
    first = d[d.budget==100].drop(columns="method").rename(columns={"parent":"method"})
    paired = first.merge(ref,on=ID+["membership_key"],how="inner",validate="many_to_one")
    assert len(paired) == len(first)
    for col in ("mlp","one_nn"):
        evaluated=paired[col+"_x"].notna()
        np.testing.assert_allclose(paired.loc[evaluated,col+"_x"],paired.loc[evaluated,col+"_y"],rtol=0,atol=1e-6)
    complete = d[d.budget.gt(100)].merge(ref[ID+["membership_key"]].rename(columns={"method":"parent","membership_key":"parent_key"}),on=KEY+["parent"],validate="many_to_one")
    assert len(complete)==len(d)-len(first)
    assert complete.parent_key.notna().all()
    assert complete.membership_key.ne(complete.parent_key).all()
    for path in HERE.glob("*/certificates/*_release.json"):
        meta=json.loads(path.read_text())
        assert meta["rounds"][0]["shared_released_start"] and len(meta["rounds"])==14
        if meta["bank"]!="imagenet50" and meta["method"]=="cross_release":continue
        for rec in meta["rounds"][1:]:
            if meta["method"] in PAIR_RELEASE:
                assert rec["formula"]==meta["method"] and "neighbor_source" not in rec
                assert not rec["fallback"]
            elif meta["bank"]!="imagenet50":
                assert rec["neighbor_source"]=="unit cosine before RBF"
                assert 0<=rec["underflow_rows"]<=rec["sampled_targets"]
            same=rec["native_margin_sha256"]==rec["effective_weight_sha256"]
            assert same==rec["fallback"]
            if same:assert rec["max_proposed_weight"]<=1.00001e-12
    for path in HERE.glob("*/rounds/*/*/*.json"):
        if path.parent.name.endswith("_release"):
            continue
        rec=json.loads(path.read_text())
        hit=d[(d.bank==rec["bank"]) & (d.condition==rec["condition"]) & (d.method==rec["method"]) & (d.budget==rec["budget"])]
        if len(hit):
            assert hit.membership_key.item()==rec["membership_key"] and hit.annotation_sha256.item()==rec["annotation_sha256"]
            assert len(set(rec["selected_global"]))==100


def contrast(d,ref,metric):
    controls=ref[ref.method.isin(PAPERS)].pivot(index=KEY, columns="method",values=metric)
    controls["best_three"]=controls[CORE].max(axis=1,skipna=False)
    controls["best_eight"]=controls[PAPERS].max(axis=1,skipna=False)
    x=d[d[metric].notna()].set_index(KEY).join(controls,how="left",validate="many_to_one")
    assert x.best_three.notna().all()
    x["parent_accuracy"]=np.select([x.parent.eq("maxherding"),x.parent.eq("probcover"),x.parent.eq("pc_calibrated")],
                                    [x.maxherding,x.probcover,x.pc_calibrated],default=x.released_uherding)
    x["metric"]=metric
    x["accuracy"]=x[metric]
    x["family"]=x.method.str.split("_").str[0].replace({"exact":"cross"})
    x["part"]=np.where(x.index.get_level_values("budget").isin(SCREEN),"screen","additional")
    x["strongest_three"]=x[CORE].idxmax(axis=1)
    for name in ("parent_accuracy","best_three","best_eight","uherding","released_uherding"):
        x[name.replace("_accuracy","")+"_pp"]=(x.accuracy-x[name]).round(6)
    return x.drop(columns=["mlp","one_nn"]).reset_index()


def aggregate(pairs):
    keys=["bank","condition","method","family","parent","metric"]
    all_rows=pd.concat([pairs,pairs.assign(part="all")],ignore_index=True)
    result=[]
    for name in ("parent","best_three","best_eight","uherding","released_uherding"):
        f=all_rows.dropna(subset=[name+"_pp"])
        g=f.groupby(keys+["part"])[name+"_pp"].agg(cells="size",wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp="mean").reset_index()
        g["reference"]=name
        g["complete"]=g.cells.eq(g.part.map({"all":14,"screen":4,"additional":10}))
        result.append(g)
    return pd.concat(result,ignore_index=True)


def main():
    d=read_scores()
    ref=pd.read_csv(LIB/"graph_variance_weight_20261211"/"accuracy.csv")
    validate(d,ref)
    pairs=pd.concat([contrast(d,ref,m) for m in ("mlp","one_nn")],ignore_index=True)
    summary=aggregate(pairs)
    write(d,HERE/"accuracy.csv")
    write(pairs,HERE/"paired.csv")
    write(summary,HERE/"summary.csv")
    z=summary[(summary.part=="all") & (summary.metric=="mlp") & (summary.condition=="clean") & (summary.reference=="parent") & summary.complete]
    print(z[["bank","method","parent","wins","ties","mean_pp"]].round(3).to_string(index=False))
    for f in FAMILY:
        complete=z[z.family.eq(f) & z.parent.isin(["probcover","maxherding"])]
        if len(complete)==6:
            assert complete[["parent","bank"]].drop_duplicates().shape[0]==6
            print(f,"majority+positive:",((complete.wins>7) & (complete.mean_pp>0)).sum(),"/6",
                  "strong:",((complete.wins>=12) & (complete.mean_pp>=.5)).sum(),"/6")


if __name__=="__main__":
    main()
