import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from model import check, predict, refined_support, unit

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")


def sha(path):
    with Path(path).open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()


def membership(rows,obs):
    h=hashlib.sha256()
    for x in (rows,obs):
        v=np.ascontiguousarray(x,dtype=np.int64);h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def maps(geom,raw,test):
    hashes=json.loads((geom/"manifest.json").read_text())["files"]
    files=[geom/"local_train.npy",geom/"local_test.npy"]
    for f in files: assert sha(f)==hashes[f.name]
    mu=raw.mean(axis=0)
    return {"simple":(unit(raw-mu),unit(test-mu)), "local":tuple(np.load(p,mmap_mode="r") for p in files)}


def inputs(bank,method):
    if bank=="fresh_simclr":
        sys.path.insert(0,str(LIB/"prototype_jackknife_20261212"))
        from orders import checked_inputs, DATA, FULL
        rows,cases=checked_inputs()
        geo=json.loads((FULL/"geometry.json").read_text())
        order=DATA/"orders"/(method+".npy")
        assert sha(order)==geo["orders"][method]
        train=np.load(DATA/"eligible.npy",mmap_mode="r");test=np.load(DATA/"test.npy",mmap_mode="r")
        cached=Path("/private/tmp/peer-gate-fresh-20261212")
        np.testing.assert_array_equal(np.load(cached/"eligible_rows.npy"),rows)
        return np.load(DATA/"kernel.npy",mmap_mode="r"),np.load(order),rows,cases,np.load(DATA/"test_targets.npy"),maps(cached,train,test)
    raise ValueError(f"Unknown local bank {bank}")


def archive(bank,method):
    sys.path.insert(0,str(LIB/"prototype_maxherding_20261211"))
    from maxhead import PROTO,read_order,t
    t.CASES=CASES
    _,src,view,rows,hashes,obs,truth=t.archive(bank)
    d=LIB/"directional_label_weight_20261212"/bank
    meta=t.read(d/"geometry.json")
    assert meta["eligible_sha256"]==sha(src/"inputs/eligible.npy") and sha(meta["kernel"])==meta["kernel_sha256"]
    order=read_order(bank,src,"clean",method,rows)
    geom=LIB/"prototype_maxherding_20261211"/bank/"geometry" if bank=="imagenet50" else PROTO/"confirmation"/bank/"geometry"
    raw,test=(np.load(view/f"{s}_features.npy",mmap_mode="r") for s in ("train","test"))
    return np.load(meta["kernel"],mmap_mode="r"),order,rows,{c:(0,hashes[c][1],y) for c,y in obs.items()},truth,maps(geom,raw,test)


def update(kernel,order,start,end,best,owner):
    for pos in range(start,end,20):
        ids=order[pos:min(pos+20,end)]
        sim=kernel[ids];where=sim.argmax(0)
        v=sim[where,np.arange(len(owner))]
        take=v>best
        owner[take]=pos+where[take];best[take]=v[take]


def measure(bank,method):
    check()
    kernel,order,rows,cases,truth,features=(inputs if bank=="fresh_simclr" else archive)(bank,method)
    assert len(order)==len(np.unique(order))==1400
    out=HERE/bank/method
    out.mkdir(parents=True,exist_ok=True)
    records=[];best=np.full(len(rows),-np.inf);owner=np.full(len(rows),-1,int);start=0
    for b in (100,400,800,1400):
        update(kernel,order,start,b,best,owner);start=b
        assert (owner>=0).all() and (owner<b).all()
        ix=order[:b];predictions={}
        for head,(train,test) in features.items():
            supports,n,length=refined_support(train,ix,owner)
            assert sum(n)==len(rows)
            for c,(draw,digest,labels) in cases.items():
                y=labels[ix]
                r=dict(bank=bank,method=method,head=head,condition=c,draw=draw,budget=b,seed=0,
                       annotation_sha256=digest,membership_key=membership(rows[ix],y),test_count=len(truth),
                       direction_length_mean=float(length.mean()),empty_cells=int((n==0).sum()))
                for kind,x in supports.items():
                    v=predict(test,x,y,head=="simple")
                    r[kind]=100*np.mean(v==truth)
                    predictions[c+"_"+head+"_"+kind]=v.astype(np.uint8)
                records.append(r)
        p=out/f"{b}.pending.npz";np.savez_compressed(p,**predictions);p.replace(out/f"{b}.npz")
        p=out/"accuracy.pending"
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
        p.replace(out/"accuracy.csv")
        print(bank,method,b,len(records),flush=True)


if __name__=="__main__":
    measure(*sys.argv[1:])
