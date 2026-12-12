import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from model import check,directions

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def membership(rows,labels):
    h=hashlib.sha256()
    for a in (rows,labels):
        v=np.ascontiguousarray(a,dtype=np.int64)
        h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def cached_maps(path):
    pins=json.loads((path/"manifest.json").read_text())["files"]
    data={}
    for head in ("local","global"):
        pair=[path/f"{head}_{split}.npy" for split in ("train","test")]
        assert all(sha(x)==pins[x.name] for x in pair)
        data[head]=tuple(np.load(x,mmap_mode="r") for x in pair)
    return data


def inputs(bank):
    if bank=="fresh_simclr":
        sys.path.insert(0,str(LIB/"prototype_asymmetric_20261211/fresh_simclr"))
        import measure
        _,_,truth,rows,ids,labels=measure.inputs()
        return truth,rows,ids,labels,cached_maps(Path("/private/tmp/peer-gate-fresh-20261212"))
    if bank.startswith("stl"):
        sys.path.insert(0,str(LIB/"prototype_asymmetric_20261211/fresh_simclr"))
        import measure
        path=Path("/private/tmp/flip-agreement-20261212/shared/stl")
        manifest=json.loads((path/"manifest.json").read_text())
        for name,pin in manifest["inputs"].items():
            assert sha(path/name)==pin
        arrays=[np.load(path/(x+".npy"),mmap_mode="r") for x in ("canonical","test","truth","eligible")]
        train,test,truth,rows=arrays
        np.testing.assert_array_equal(rows,np.arange(5000))
        np.testing.assert_array_equal(np.bincount(truth),np.full(10,800))
        order=path/"base_orders/maxherding.npy"
        assert sha(order)==manifest["orders"][order.name]
        labels={}
        for tag,pin in manifest["annotations"].items():
            case,n=tag.split("_")
            if int(n)==int(bank[-2:]) or (case=="clean" and bank=="stl21"):
                file=path/(tag+".npy");assert sha(file)==pin
                labels[case]=(int(n),pin,np.load(file))
        measure.transfer.ROOT=measure.CACHE
        features=measure.transfer.original(False)["feature_banks"](train,test,measure.transfer.neighbors(train))
        return truth,rows,np.load(order),labels,{h:features[h] for h in ("local","global")}
    sys.path.insert(0,str(LIB/"prototype_maxherding_20261211"))
    from maxhead import PROTO,native_archive,t
    t.CASES=CASES
    _,_,sets,rows,ids,y,hashes=native_archive(bank)
    geom=LIB/"prototype_maxherding_20261211"/bank/"geometry" if bank=="imagenet50" else PROTO/"confirmation"/bank/"geometry"
    return sets["official_test"][1],rows,ids,{c:(0,hashes[c],v) for c,v in y.items()},cached_maps(geom)


def evaluate(bank,full=False):
    check()
    truth,rows,ids,labels,maps=inputs(bank)
    assert len(ids)==len(np.unique(ids))==1400
    folder=HERE/bank;folder.mkdir(exist_ok=True)
    records=[]
    for name,(train,test) in maps.items():
        assert train.shape[0]==len(rows) and test.shape[0]==len(truth)
        np.testing.assert_allclose(np.linalg.norm(train,axis=1),1,atol=2e-5,rtol=0)
        mean=np.mean(train,axis=0,dtype=np.float64)
        cov=np.zeros((train.shape[1],train.shape[1]))
        for lo in range(0,len(train),1024):
            z=train[lo:lo+1024]-mean
            cov+=z.T@z
        cov/=len(train)
        for b in (range(100,1401,100) if full else (100,400,800,1400)):
            ix=ids[:b]
            for case,(draw,pin,y) in labels.items():
                assert isinstance(pin,str) and len(pin)==64
                labs=y[ix]
                classes,d=directions(train[ix],labs,mean,cov)
                rec=dict(bank=bank,head=name,condition=case,draw=draw,budget=b,seed=0,
                         membership_key=membership(rows[ix],labs),annotation_sha256=pin,test_count=len(truth))
                for key,vectors in d.items():
                    scores=test@vectors.T
                    if key=="liang_euclidean":
                        scores=2*scores-(vectors**2).sum(1)
                    rec[key]=100*np.mean(classes[scores.argmax(1)]==truth)
                records.append(rec)
        dest=folder/("full.csv" if full else "accuracy.csv")
        tmp=dest.with_suffix(".pending")
        with tmp.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(records)
        tmp.replace(dest)
        print(bank,name,len(records),flush=True)


if __name__=="__main__":
    evaluate(sys.argv[1],"--full" in sys.argv[2:])
