"""Evaluate both original selectors and both fixed weights on the identical label vectors."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent
sys.path.insert(0,str(LIB/"relative_density_weight_20261212"))
if __name__ != "__main__" or sys.argv[1:] != ["report"]:
    import score as native
sys.path.insert(0,str(LIB))
from paired_acquisition_scores import CORE,KEY,compare,summarize,write


def data(bank):
    rows,x,test,truth,cases=native.data(bank)
    if bank=="stl":
        folder=Path("/private/tmp/flip-agreement-20261212/shared/stl")
        meta=json.loads((folder/"manifest.json").read_text())
        for tag,pin in meta["annotations"].items():
            if tag.startswith("asym"):
                case,draw=tag.split("_")
                path=folder/(tag+".npy");assert native.sha(path)==pin
                cases[case,int(draw)]=(np.load(path)[rows],pin)
    return rows,x,test,truth,cases


def order(bank,arm,case,draw):
    if arm not in CORE:
        parent="probcover" if arm.endswith("_pc") else "maxherding"
        kind=arm.split("_")[0]
        path=ROOT/bank/f"{parent}_{kind}.npy"
        cert=json.loads(path.with_suffix(".json").read_text())
        assert native.sha(path)==cert["order_sha256"] and len(cert["steps"])==13
        return np.load(path)
    base=native.DATA if bank=="cifar" else native.STL_DATA
    if arm!="uherding":
        path=base/"orders"/(arm+".npy")
        audit=json.loads((ROOT/bank/(arm+"_unit.json")).read_text())
        assert native.sha(path)==audit["parent_order_sha256"]
        return np.load(path)
    if bank=="cifar":
        path=base/"orders"/f"uherding_{case}_{draw}.npy"
    elif case.startswith("asym"):
        path=LIB/"augmentation_stability_20261212/stl/orders"/f"uherding_{case}_{draw}.npz"
        with np.load(path) as f:
            return f["local"].copy()
    else:
        name="clean" if case=="clean" else case+f"_draw{draw}"
        path=base/"orders"/("uherding_"+name+".npy")
    return np.load(path)


def evaluate(bank,arm):
    rows,raw,test,truth,cases=data(bank)
    x,z=native.unit(raw),native.unit(test)
    source=native.original_checks(bank)
    cached=source[source.method.eq(arm)].set_index(native.KEY)
    fitter=native.build_fitter(bank,raw,test,truth)
    original=native.DATA if bank=="cifar" else native.STL_DATA
    first=np.load(original/"orders/maxherding.npy")[:100]
    key=next(k for k in cases if k[0]=="clean")
    clean,pin=cases[key]
    verified=source[(source.method=="maxherding")&(source.condition=="clean")&(source.budget==100)&(source.metric=="mlp")]
    assert len(verified)==1 and verified.annotation_sha256.iloc[0]==pin
    np.testing.assert_allclose(fitter(first,clean[first]),verified.accuracy.iloc[0],atol=1e-6,rtol=0)
    out=ROOT/bank;out.mkdir(exist_ok=True)
    dest=out/(arm+"_scores.csv")
    records=pd.read_csv(dest).to_dict("records") if dest.is_file() else []
    done={(r["condition"],r["draw"],r["budget"],r["metric"]):r for r in records}
    previous={}
    for (case,draw),(y,pin) in cases.items():
        hist=order(bank,arm,case,draw)
        assert len(hist)==len(np.unique(hist))==1400 and 0<=hist.min()<=hist.max()<len(rows)
        if arm=="uherding" and bank=="stl" and case.startswith("asym"):
            refpath=LIB/"augmentation_stability_20261212/stl/orders"/f"uherding_{case}_{draw}.npz"
            with np.load(refpath) as check:
                np.testing.assert_array_equal(check["rows"],rows[hist])
                np.testing.assert_array_equal(check["known"],y[hist])
        order_key=hist.tobytes()
        if order_key not in previous:
            previous[order_key]=native.nearest_order(bank,x,z,hist)
        near=previous[order_key]
        for b in range(100,1401,100):
            chosen=hist[:b];key=native.membership(rows[chosen],y[chosen])
            for metric in (("one_nn","mlp") if b in native.CENTER else ("one_nn",)):
                idx=case,draw,b,metric
                if idx in done:
                    assert done[idx]["membership_key"]==key
                    continue
                refkey=(case,draw,0,b,metric,pin,len(truth))
                if metric=="one_nn":
                    value=100*np.mean(y[near[b]]==truth)
                elif refkey in cached.index:
                    saved=cached.loc[refkey]
                    assert saved["membership_key" if bank=="cifar" else "membership_sha256"]==key
                    value=saved.accuracy
                else:
                    value=fitter(chosen,y[chosen])
                if refkey in cached.index:
                    np.testing.assert_allclose(value,cached.loc[refkey].accuracy,atol=1e-6,rtol=0)
                rec=dict(bank=bank,method=arm,condition=case,draw=draw,budget=b,seed=0,metric=metric,
                         annotation_sha256=pin,membership_key=key,test_count=len(truth),accuracy=value)
                records.append(rec);done[idx]=rec
        write(pd.DataFrame(records),dest)
        print(bank,arm,case,draw,len(records),flush=True)


def report():
    files=sorted(ROOT.glob("*/*_scores.csv"))+sorted((ROOT/"confirmation_cifar").glob("*.csv"))
    raw=pd.concat((pd.read_csv(path) for path in files),ignore_index=True)
    index=KEY+["method","draw","metric"]
    assert raw.groupby(index)[["membership_key","accuracy"]].nunique().le(1).all().all()
    raw=raw.drop_duplicates(index)
    tables=[]
    for bank,frame in raw.groupby("bank"):
        if not set(CORE)<=set(frame.method):
            continue
        index=KEY+["method","draw"]
        wide=frame.pivot(index=index,columns="metric",values="accuracy").reset_index()
        arms={f"shared_{p}":[f"independent_{p}"] for p in ("pc","max")}
        candidates=wide[~wide.method.isin(CORE)]
        references=wide[wide.method.isin(CORE)]
        if candidates.empty:
            continue
        shared=candidates.merge(references[KEY+["draw"]].drop_duplicates(),on=KEY+["draw"],validate="many_to_one")
        table=compare(shared,references,arms,arms)
        if len(table):
            tables.append(table)
    if tables:
        paired=pd.concat(tables,ignore_index=True)
        write(paired,ROOT/"paired.csv");write(summarize(paired),ROOT/"summary.csv")
    print(raw.groupby(["bank","metric"]).size().to_dict())


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        evaluate(*sys.argv[1:])
