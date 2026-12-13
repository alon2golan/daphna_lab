"""Verify selected IDs, measure set changes, and apply the same archived cosine 1NN."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ablation_report import complete

HERE=Path(__file__).resolve().parent
GRID=tuple(range(100,1401,100))
RAW=HERE.parent/"selection_pilot_20261212"
sys.path.insert(0,str(RAW))
import bank as source
from report import nearest

KEY=["bank","condition","seed","method","budget","annotation_sha256"]
CTRL=("maxherding","probcover")
PARENT={"pc":"probcover","release":"released_uherding","max":"maxherding"}


def ledger():
    items=[]
    for group in ("geometry","ballrep","maxrepeat"):
        for path in sorted((HERE/group).glob("[12]/*/*/current.csv")):
            d=pd.read_csv(path)
            if group=="geometry":
                d=d[~(d.bank.eq("imagenet50")&d.method.eq("probcover"))]
                d["method"]=d.method.replace({"chance_margin":"adjusted_max"})
            if group=="ballrep":
                d=d[~d.method.eq("pc_r090")].copy()
                assert d.radius.eq(.85).all()
                d["method"]=d.method.replace({"pc_r085":"probcover"})
            items.append(d)
    items.append(pd.read_csv(HERE/"released_seeds.csv"))
    d=pd.concat(items,ignore_index=True)
    assert len(d)==1008 and set(d.seed)=={1,2}
    simpler=complete()
    if simpler is not None:d=pd.concat([d,simpler],ignore_index=True)
    if (HERE/"validation_observed.csv").exists():
        d=pd.concat([d,pd.read_csv(HERE/"validation_observed.csv")],ignore_index=True)
        assert len(d)==1428+(252 if simpler is not None else 0)
    if (HERE/"followmax_observed.csv").exists():
        d=pd.concat([d,complete(extra=True)],ignore_index=True)
        assert len(d)==1750
    assert not d.duplicated(KEY).any()
    assert d.groupby(KEY[:4]).budget.apply(lambda s:tuple(sorted(s))==GRID).all()
    return d[KEY+["membership_key","mlp","test_count"]]


def order_path(b,c,s,m):
    if m in CTRL:return None
    if m=="released_uherding" or m.endswith("_release"):
        return Path("validation_u" if s==3 else "releasecheck")/str(s)/m/b/c/"1400.npz"
    if m=="regret_max" or (m=="regret_pc" and b!="imagenet50"):
        return Path("ablate")/str(s)/b/c/m/"scratch"/b/"evaluation"/"orders"/c/(m+".npz")
    path=Path("validation") if s==3 else Path(
        "geometry" if m=="adjusted_max" else
        "ballrep" if b=="imagenet50" and m.endswith("_pc") else
        "replicas")/str(s)
    return path/b/c/"scratch"/b/"evaluation"/"orders"/c/(("margin_max" if m=="uherding" else m)+".npz")


def order(b,c,s,m,eligible,y):
    path=order_path(b,c,s,m)
    if m=="maxherding":
        return source.histories(b,eligible)[m]
    if m=="probcover":
        path=HERE.parent/"radius_screen_20261212"/b/"orders"/("pc_r085.npz" if b=="imagenet50" else "pc_r065.npz")
    else:
        path=source.CACHE/HERE.name/path
    with np.load(path,allow_pickle=False) as r:
        if path.name=="1400.npz":
            assert len(r["previous"])==1300 and len(r["q"])==100 and np.isin(r["q"],r["can"]).all()
            return np.r_[r["previous"],r["q"]]
        a=r["local"]
        np.testing.assert_array_equal(eligible[a],r["rows"])
        if m!="probcover":np.testing.assert_array_equal(y[a],r["known"])
        return a


def check():
    readout=nearest()
    frame=ledger()
    old=pd.read_csv(HERE/"radius_scores.csv")
    old=old[old.method.eq("maxherding")|(old.method.eq("plain")&old.radius.eq(np.where(old.bank.eq("imagenet50"),.85,.65)))].copy()
    old["method"]=old.method.replace({"plain":"probcover"})
    old=old.set_index(["bank","condition","method","budget"])
    out=[]
    for b,bf in frame.groupby("bank"):
        x,_,_,eligible,labels,tx,truth=source.validated(b)
        if b!="imagenet50":
            assert set(bf.condition)=={"clean","cifar100n"}
            clean=bf[bf.condition.eq("clean")]
            human=bf[bf.condition.eq("cifar100n")]
            assert human.annotation_sha256.eq(source.HUMAN_SHA).all()
            assert set(zip(clean.method,clean.seed))==set(zip(human.method,human.seed))
        cache={}
        for (c,s),f in bf.groupby(["condition","seed"]):
            y=labels[c]
            assert f.annotation_sha256.eq(source.metadata(b)["annotations"][c][1]).all()
            assert f.test_count.eq(len(truth)).all()
            orders={m:order(b,c,s,m,eligible,y) for m in f.method.unique()}
            for m,idx in orders.items():
                assert len(idx)==len(set(idx))==1400 and idx.min()>=0 and idx.max()<len(x)
                par=m if m in CTRL or m in ("uherding","released_uherding") else PARENT[m.rsplit("_",1)[1]]
                if par!=m:np.testing.assert_array_equal(idx[:100],orders[par][:100])
                key=idx.astype("<i8").tobytes()
                if key not in cache:cache[key]=readout(x,tx,idx)
                closest=cache[key]
                for i,rec in enumerate(f[f.method.eq(m)].sort_values("budget").to_dict("records")):
                    a=idx[:rec["budget"]]
                    assert source.membership(eligible[a],y[a])==rec["membership_key"],(b,c,s,m,i)
                    assert np.isin(closest[i],a).all()
                    score=100*np.mean(y[closest[i]]==truth)
                    if m in CTRL:
                        prior=old.loc[b,c,m,rec["budget"]]
                        assert prior.membership_key==rec["membership_key"]
                        np.testing.assert_allclose(score,prior.one_nn,rtol=0,atol=1.e-6)
                    changed=len(set(a)-set(orders[par][:len(a)]))
                    if m in ("cross_max","cross_pc"):assert (changed==0)==(i==0)
                    out.append(dict(**rec,parent=par,one_nn=score,changed=changed))
            print(b,c,s,len(orders),"verified trajectories",flush=True)
    d=pd.DataFrame(out).sort_values(KEY)
    assert len(d)==len(frame)
    d.to_csv(HERE/"selection_audit.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    if sys.argv[1:]==["--paths"]:
        for key in ledger().groupby(KEY[:4]).groups:
            p=order_path(*key)
            if p is not None:print(p)
    else:
        check()
