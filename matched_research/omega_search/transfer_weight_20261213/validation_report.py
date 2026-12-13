"""Keep seed 3 sealed until all five paired datasets and six arms have finished."""
import json
import numpy as np
import pandas as pd

from report import HERE,HUMAN,KEY,GRID,write
from validation import bootstrap,jobs

CONTROL=["maxherding","uherding","probcover","released_uherding"]
PARENT={"cross_pc":"probcover","cross_max":"maxherding"}
PLAIN=CONTROL[3]


def read():
    records=[]
    histograms={}
    for bank,case,seed in jobs():
        folder=HERE/"validation"/bank/case
        latest=folder/"correctness.json"
        released=HERE/"validation_u"/seed/PLAIN/bank/case/"current.csv"
        if not latest.exists() or not released.exists():return
        scores=pd.read_csv(folder/"current.csv")
        assert set(scores.method)==set(CONTROL[:3]+list(PARENT))
        base=pd.read_csv(released)
        if len(base)!=14:return
        assert base.method.eq(PLAIN).all() and base.bandwidth.gt(0).all() and base.temperature.gt(0).all()
        fresh=base[base.budget.gt(100)]
        assert fresh.native_margin.eq(fresh.weight).all()
        assert fresh.probe.str.fullmatch("[a-f0-9]{64}").all()
        both=pd.concat([scores,base[scores.columns]],ignore_index=True)
        assert both.bank.eq(bank).all() and both.condition.eq(case).all()
        assert both.seed.eq(3).all() and both.annotation_sha256.nunique()==1
        if case=="cifar100n":assert both.annotation_sha256.eq(HUMAN).all()
        assert both.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
        assert both.device.nunique()==1 and both.mlp.between(0,100).all()
        n=both.mlp*both.test_count/100
        np.testing.assert_allclose(n,n.round(),atol=1.e-8,rtol=0)
        both["mlp"]=(100*n.round()/both.test_count).round(6)
        assert both.membership_key.str.fullmatch("[a-f0-9]{64}").all()
        assert both.prediction_sha256.str.fullmatch("[a-f0-9]{64}").all()
        g=both.groupby("method")
        assert len(both)==84 and g.budget.apply(lambda t:tuple(t)==GRID).all()
        for m,p in {**PARENT,"uherding":"maxherding"}.items():
            a,b=(both[both.method.eq(t)].set_index("budget") for t in (m,p))
            assert a.membership_key.eq(b.membership_key).eq(a.index==100).all()
            assert a.at[100,"prediction_sha256"]==b.at[100,"prediction_sha256"]
        records.append(both)
        histograms[bank,case]=json.loads(latest.read_text())
    return pd.concat(records,ignore_index=True),histograms


def verify_orders(d):
    pilot=pd.read_csv(HERE/"radius_scores.csv")
    main=pilot[pilot.method.isin(CONTROL+list(PARENT)+["plain"])].copy()
    main=main[main.radius.isna()|main.radius.eq(np.where(main.bank.eq("imagenet50"),.85,.65))]
    main["method"]=main.method.replace({"plain":"probcover"})
    keys=[k for k in KEY if k!="seed"]+["method"]
    x=d.merge(main[keys+["membership_key"]],on=keys,suffixes=("","_old"),validate="one_to_one")
    assert len(x)==len(d)==420
    same=x.membership_key.eq(x.membership_key_old)
    fixed=x.method.isin(["probcover","maxherding"])
    assert same[fixed].all()
    assert same[x.budget.eq(100)].eq(x.loc[x.budget.eq(100),"method"].ne(PLAIN)).all()
    assert (~same[~fixed]).groupby([x.bank,x.condition,x.method]).any().all()
    older=pd.read_csv(HERE/"released_seeds.csv")
    c=d[d.budget.eq(100)&d.method.eq(PLAIN)]
    prior=c.merge(older[older.method.eq(PLAIN)],on=keys,suffixes=("","_old"),validate="one_to_many")
    assert len(prior)==2*len(c) and prior.membership_key.ne(prior.membership_key_old).all()


def analyse(d,hist):
    control=d[d.method.isin(CONTROL)].pivot(index=KEY,columns="method",values="mlp")
    assert control[CONTROL].notna().all().all()
    control["best_four"]=control[CONTROL].max(axis=1)
    z=d[d.method.isin(PARENT)].merge(control.reset_index(),on=KEY,validate="many_to_one")
    z["parent"]=z.method.map(PARENT)
    z["parent_accuracy"]=np.where(z.parent.eq("probcover"),z.probcover,z.maxherding)
    z["accuracy"]=z.mlp
    z["parent_pp"]=(z.accuracy-z.parent_accuracy).round(6)
    z["best_four_pp"]=(z.accuracy-z.best_four).round(6)
    rows=[]
    for (bank,case,m),g in z.groupby(["bank","condition","method"]):
        h=bootstrap(hist[bank,case][m])
        assert h["n"]==g.test_count.unique().item()
        np.testing.assert_allclose(g.parent_pp.mean(),h["mean_pp"],rtol=0,atol=1.e-8)
        rows.append(dict(bank=bank,condition=case,method=m,parent=g.parent.iat[0],seed=3,**h,
                         wins=int(g.parent_pp.gt(0).sum()),ties=int(g.parent_pp.eq(0).sum()),
                         wins_four=int(g.best_four_pp.gt(0).sum()),gain_four=g.best_four_pp.mean()))
    return z,pd.DataFrame(rows)


def main():
    data=read()
    if data is None:return
    d,hist=data
    verify_orders(d)
    z,summary=analyse(d,hist)
    fresh=pd.read_csv(HERE/"vote_repeats.csv")
    fresh=fresh[fresh.method.isin(PARENT)]
    fields=KEY+["method","parent","accuracy","parent_accuracy","best_four","parent_pp","best_four_pp"]
    all_three=pd.concat([fresh[fields],z[fields]],ignore_index=True)
    keys=[k for k in KEY if k!="seed"]+["method","parent"]
    grouped=all_three.groupby(keys)
    assert len(all_three)==420 and grouped.seed.nunique().eq(3).all()
    means=grouped[["accuracy","parent_accuracy","best_four","parent_pp","best_four_pp"]].mean().reset_index()
    write(d,HERE/"validation_observed.csv")
    write(z,HERE/"validation_pairs.csv")
    write(summary,HERE/"validation_intervals.csv")
    write(means,HERE/"validation_means.csv")


if __name__=="__main__":main()
