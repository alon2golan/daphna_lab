"""Validate simultaneous paired acquisition reruns and aggregate only complete comparisons."""
import pandas as pd
import numpy as np

from report import HERE, CORE, ID, KEY, HUMAN, write
from recheck import BUDGETS

ARMS=CORE+["cross_pc","cross_max"]
FIELDS=["bank","condition","method","budget","acquisition_seed","eval_seed","annotation_sha256",
        "membership_key","test_count","mlp","prediction_sha256","device"]


def pairs(raw,archive):
    x=raw[FIELDS].copy()
    assert x.acquisition_seed.eq(x.eval_seed).all()
    assert x.eval_seed.isin([0,1,2]).all() and x.method.isin(ARMS).all()
    assert x.budget.isin(BUDGETS).all() and x.mlp.between(0,100).all()
    assert x.condition.isin(["clean","cifar100n"]).all()
    assert x[x.condition.eq("cifar100n")].annotation_sha256.eq(HUMAN).all()
    assert x.test_count.eq(np.where(x.bank=="imagenet50",2500,10000)).all()
    x=x.rename(columns={"acquisition_seed":"seed"})
    assert not x.duplicated(ID).any()
    assert all(x[col].str.fullmatch("[0-9a-f]{64}").all() for col in ("membership_key","prediction_sha256"))
    pin=[k for k in ID if k!="seed"]
    ref=archive[pin+["membership_key"]].rename(columns={"membership_key":"archived"})
    y=x.merge(ref,on=pin,validate="many_to_one")
    assert len(y)==len(x)
    same=y.budget.eq(100)|y.method.isin(["maxherding","probcover"])|y.seed.eq(0)
    assert y[same].membership_key.eq(y[same].archived).all()
    complete=[]
    for name,g in y.groupby(["bank","condition","seed"]):
        if len(g)!=len(ARMS)*len(BUDGETS):continue
        assert g.device.nunique()==1
        assert g[g.budget.eq(100)].groupby("membership_key").prediction_sha256.nunique().eq(1).all()
        if name[-1]:
            z=g[~g.method.isin(["probcover","maxherding"])]
            assert z.membership_key.ne(z.archived).groupby(z.method).any().all()
        complete.append(g)
    if not complete:return pd.DataFrame()
    wide=pd.concat(complete).pivot(index=KEY,columns="method",values="mlp")
    assert not wide.isna().any().any()
    rows=[]
    for m,parent in [("cross_pc","probcover"),("cross_max","maxherding")]:
        z=wide.reset_index()[KEY].copy()
        z["method"],z["parent"]=m,parent
        z["accuracy"],z["parent_accuracy"]=wide[m].values,wide[parent].values
        z["best_three"]=wide[CORE].max(axis=1,skipna=False).values
        z["parent_pp"]=(z.accuracy-z.parent_accuracy).round(6)
        z["best_three_pp"]=(z.accuracy-z.best_three).round(6)
        rows.append(z)
    return pd.concat(rows,ignore_index=True)


def summarize(d):
    cols=[c for c in KEY if c!="seed"]+["parent","method"]
    a=d.groupby(cols)
    selected=a.seed.nunique().eq(3)
    # A mean of three per-seed reference maxima preserves pairing.
    return a[["accuracy","parent_accuracy","best_three","parent_pp","best_three_pp"]].mean()[selected].reset_index()


def main():
    paths=sorted(HERE.glob("replicas/*/*/*/current.csv"))
    if not paths:return
    x=pd.read_csv(HERE/"fresh_scores.csv")
    pilot=x[x.method.isin(ARMS)&x.eval_seed.eq(0)].assign(acquisition_seed=0)
    raw=pd.concat([pilot[FIELDS]]+[pd.read_csv(f) for f in paths],ignore_index=True)
    from report import LIB
    ref=pd.read_csv(LIB/"graph_variance_weight_20261211/accuracy.csv")
    src=pd.read_csv(HERE/"accuracy.csv")
    archive=pd.concat([ref[ref.method.isin(CORE)],src[src.method.isin(ARMS[3:])]])
    d=pairs(raw,archive)
    if not d.empty:
        write(d,HERE/"replica_pairs.csv")
        write(summarize(d),HERE/"replica_means.csv")


if __name__=="__main__":main()
