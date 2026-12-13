"""Audit a once-per-bank geometry decision independently of the outcome columns."""
import numpy as np
import pandas as pd

from report import CORE, KEY, ID, HERE, LIB, GRID, HUMAN, write


def support():
    x=pd.read_csv(LIB/"radius_screen_20261212/class_counts.csv")
    rows=x[x.budget.eq(100)&x.radius.eq(.65)][["bank","eligible","isolated_count"]]
    assert len(rows)==rows.bank.nunique()==3
    return {row.bank:(row.eligible-row.isolated_count,row.eligible) for row in rows.itertuples()}


def pilot():
    rows=[]
    data=pd.read_csv(HERE/"paired.csv")
    for bank,(supported,n) in support().items():
        dense=2*supported>=n
        name,parent=("cross_pc","probcover") if dense else ("chance_margin","uherding")
        x=data[data.metric.eq("mlp")&data.method.eq(name)&data.bank.eq(bank)&
               data.condition.isin(["clean","cifar100n"])].copy()
        assert x.groupby("condition").size().eq(14).all()
        x["parent"]=parent
        x["parent_accuracy"]=x[parent]
        x["fraction_supported"]=supported/n
        x["best_four"]=x[["best_three","released_uherding"]].max(axis=1,skipna=False)
        rows.append(x)
    d=pd.concat(rows,ignore_index=True)
    fields=KEY+["method","parent","fraction_supported","accuracy","parent_accuracy","best_three","best_four","best_eight"]
    extra=HERE/"encoder_pairs.csv"
    if extra.exists():
        x=pd.read_csv(extra).dropna(subset=["mlp"])
        assert x.fraction_supported.ge(.5).all()
        x=x[x.method.eq("cross_pc")].assign(parent="probcover",best_four=np.nan,best_eight=np.nan)
        d=pd.concat([d[fields],x.assign(accuracy=x.mlp)[fields]],ignore_index=True)
    d=d[fields].copy()
    assert not d.duplicated(KEY).any() and d.seed.eq(0).all()
    assert d.loc[d.budget.eq(100)].eval("accuracy==parent_accuracy").all()
    for k in ["parent_accuracy","best_three","best_four","best_eight"]:
        d[k.replace("_accuracy","")+"_pp"]=(d.accuracy-d[k]).round(6)
    write(d,HERE/"rule_pilot.csv")


def check(group,reference,bank,case,seed):
    count,n=support()[bank]
    choice,parent=("cross_pc","probcover") if count*2>=n else ("chance_margin","uherding")
    assert group.bank.eq(bank).all() and group.condition.eq(case).all() and group.seed.eq(seed).all()
    assert group.supported.eq(count).all() and group.eligible.eq(n).all()
    assert group.chosen.eq(choice).all() and group.parent.eq(parent).all()
    assert group.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
    assert group.mlp.between(0,100).all() and set(group.method)==set(CORE+[choice])
    assert group.annotation_sha256.nunique()==1 and group.device.nunique()==1
    if case=="cifar100n":assert group.annotation_sha256.eq(HUMAN).all()
    assert group.budget.isin(GRID).all() and group.groupby("budget").size().eq(4).all()
    assert group.membership_key.str.fullmatch("[0-9a-f]{64}").all()
    assert group.prediction_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert not group.duplicated(ID).any()
    base=reference[reference.bank.eq(bank)&reference.condition.eq(case)&reference.method.isin(CORE+[choice])]
    z=group.merge(base[[*ID,"membership_key"]].drop(columns="seed").rename(columns={"membership_key":"old"}),
                  on=[c for c in ID if c!="seed"],validate="one_to_one")
    assert len(z)==len(group)
    same=z.budget.eq(100)|z.method.isin(["maxherding","probcover"])|z.seed.eq(0)
    assert z[same].membership_key.eq(z[same].old).all()
    if seed>0 and len(z)==56:
        for m in [choice,"uherding"]:
            a=z[z.method.eq(m)]
            assert a.membership_key.ne(a.old).any()
    starts=group[group.budget.eq(100)]
    assert starts.groupby("membership_key").prediction_sha256.nunique().eq(1).all()
    assert starts[starts.method.isin([choice,parent])].membership_key.nunique()==1
    wide=group.pivot(index=KEY,columns="method",values="mlp")
    idx=group.pivot(index=KEY,columns="method",values="membership_key")
    assert idx[choice].eq(idx[parent]).eq(idx.index.get_level_values("budget")==100).all()
    out=wide.reset_index()
    out["method"],out["parent"]=choice,parent
    out["accuracy"],out["parent_accuracy"]=out[choice],out[parent]
    out["best_three"]=out[CORE].max(axis=1,skipna=False)
    out["parent_pp"]=(out.accuracy-out.parent_accuracy).round(6)
    out["best_three_pp"]=(out.accuracy-out.best_three).round(6)
    return out[KEY+["method","parent",*CORE,"accuracy","parent_accuracy","best_three","parent_pp","best_three_pp"]]


def means(d,seeds):
    selected=d[d.seed.isin(seeds)]
    a=selected.groupby([c for c in KEY if c!="seed"]+["method","parent"])
    fields=["accuracy","parent_accuracy","best_three","parent_pp","best_three_pp"]
    return a[fields].mean()[a.seed.nunique().eq(len(seeds))].reset_index()


def main():
    pilot()
    paths=sorted(HERE.glob("geometry/*/*/*/current.csv"))
    if not paths:return
    ref=pd.read_csv(LIB/"graph_variance_weight_20261211/accuracy.csv")
    hist=pd.read_csv(HERE/"accuracy.csv")
    reference=pd.concat([ref[ref.method.isin(CORE)],hist[hist.method.isin(["cross_pc","chance_margin"])]])
    rows=[]
    for p in paths:
        seed,bank,case=p.relative_to(HERE/"geometry").parts[:3]
        rows.append(check(pd.read_csv(p),reference,bank,case,int(seed)))
    d=pd.concat(rows,ignore_index=True)
    assert not d.duplicated(KEY).any()
    write(d,HERE/"rule_pairs.csv")
    write(means(d,[0,1,2]),HERE/"rule_means.csv")
    write(means(d,[1,2]),HERE/"rule_new.csv")


if __name__=="__main__":main()
