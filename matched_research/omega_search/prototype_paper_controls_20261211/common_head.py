"""Frozen global and local prototype readouts on authentic U-Herding galleries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import transfer

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
TARGET=P/"prototype_maxherding_20261211"
CASES=[(d,c) for c in ("sym20","sym30","sym40","sym50") for d in (2026121201,2026121202)]


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype="<i8").tobytes()).hexdigest()


def membership(rows,y):
    h=hashlib.sha256()
    for a in (rows,y):
        z=np.ascontiguousarray(a,dtype=np.int64);h.update(str(z.shape).encode());h.update(z.tobytes())
    return h.hexdigest()


def run(bank,method,index):
    draw,c=CASES[index]
    meta=transfer.read(TARGET/"confirmation"/str(draw)/bank/"manifest.json")
    assert meta["draw"]==draw and meta["bank"]==bank
    _,src,view,elig,_,_,truth=transfer.archive(bank)
    assert transfer.sha(view/"train_features.npy")==meta["feature_sha256"] and transfer.sha(view/"test_targets.npy")==meta["test_sha256"]
    noise=Path(meta["noise_paths"][c]);nh=meta["annotations"][c]
    assert transfer.sha(noise)==nh
    order=ROOT/"fresh"/str(draw)/bank/"orders"/c/(method+".npz")
    with np.load(order,allow_pickle=False) as data:local,rows,y=(data[k] for k in ("local","rows","known"))
    assert len(local)==len(np.unique(local))==1400
    np.testing.assert_array_equal(elig[local],rows);np.testing.assert_array_equal(np.load(noise)[rows],y)
    geom=(TARGET/bank/"geometry" if bank=="imagenet50" else P/"prototype_transfer_20261211/confirmation"/bank/"geometry")
    proof=transfer.read(geom/"manifest.json");maps={}
    for head in ("local","global"):
        files=[geom/f"{head}_{t}.npy" for t in ("train","test")]
        for f in files:assert transfer.sha(f)==proof["files"][f.name]
        maps[head]=tuple(np.load(f,mmap_mode="r") for f in files)
        assert [len(a) for a in maps[head]]==[len(elig),len(truth)]
    predict=transfer.original(False)["predict"]
    results=[];oh=transfer.sha(order)
    native=ROOT/"fresh"/str(draw)/bank/"output"/(c+"_"+method+".csv")
    scored={int(r["budget"]):r for r in csv.DictReader(native.open())}
    assert set(scored)=={200,400,800,1400}
    for b in range(100,1401,100):
        k=membership(rows[:b],y[:b])
        if b in scored:assert scored[b]["membership_key"]==k and scored[b]["annotation_sha256"]==nh
        r=dict(bank=bank,draw=draw,method=method,condition=c,budget=b,seed=0,annotation_sha256=nh,
               membership_key=k,order_sha256=oh,test_count=len(truth),test_sha256=meta["test_sha256"],geometry_sha256=transfer.sha(geom/"manifest.json"))
        for h,mp in maps.items():
            prediction=predict(*mp,local[:b],y[:b],euclidean=False)
            r[h]=100*np.mean(prediction==truth);r[h+"_prediction_sha256"]=digest(prediction)
        results.append(r)
    dest=ROOT/"heads"/str(draw)/bank/(c+"_"+method+".csv");dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".pending")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    tmp.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("method");p.add_argument("index",type=int)
    a=p.parse_args();run(a.bank,a.method,a.index)
