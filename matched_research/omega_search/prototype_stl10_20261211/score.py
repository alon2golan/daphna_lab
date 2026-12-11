"""Committed four-budget outcome evaluations on the clean official test set."""
import argparse
import csv
import json
import tempfile
from pathlib import Path
import numpy as np
from study import DATA,ROOT,CASES,METHODS,FIRST,B,config,data,obs,t


def order(m,c):
    if m=="maxherding":
        author=np.load(ROOT/"authors_maxherding.npy")
        proof=t.read(ROOT/"source_replay.json")
        assert proof["commit"]=="75299cd2acaba2a47d5f5218f2b55c28f308aaf7" and len(np.unique(author))==len(author)==1400
        return author
    p=ROOT/"orders"/((m+"_"+c if m.endswith("uherding") else m)+".npz")
    with np.load(p) as h:
        rows=h["rows"]
        assert len(np.unique(rows))==len(rows) and np.isin(rows,np.arange(5000)).all()
        if m.endswith("uherding"):np.testing.assert_array_equal(h["known"],obs(c)[rows])
    return rows


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".pending")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    tmp.replace(path)


def budgets(stage):
    return FIRST if stage=="screen" else tuple(b for b in B if b not in FIRST)


def measure(c,b,m,acc,rows,known):
    from native import worker
    h=t.read(DATA/"manifest.json")["files"]["train_targets" if c=="clean" else c]
    return dict(bank="stl10",method=m,condition=c.split("_")[0],seed=0,noise_draw=(int(c.split("draw")[1]) if "draw" in c else -1),
                annotation_sha256=h,budget=b,accuracy=float(acc),test_count=8000,membership_key=worker.study.membership_key(rows,known))


def heads(stage):
    x,test,truth=[data(n) for n in ("train_features","test_features","test_targets")]
    f=t.original(False); near=t.neighbors(x); geom=f["feature_banks"](x,test,near)
    for c in CASES:
        if stage=="expand" and c.split("_")[0] not in t.read(ROOT/"gate.json")["promote"]:continue
        order_m=order("maxherding",c);y=obs(c);out=[]
        for b in budgets(stage):
            sel=order_m[:b];labels=y[sel]
            for m in ("local","global","simple"):
                pred=f["predict"](*geom[m],sel,labels,euclidean=m=="simple")
                out.append(measure(c,b,m,100*np.mean(pred==truth),sel,labels))
        save(ROOT/"authors_readouts"/f"heads_{stage}_{c}.csv",out)


def readout(index,stage):
    from native import worker
    from deep_al.vast_noisy.submission20261019 import membership,training
    c,m=[(c,m) for c in CASES for m in METHODS][index]
    if stage=="expand" and c.split("_")[0] not in t.read(ROOT/"gate.json")["promote"]:return
    order_m=order(m,c);y=obs(c)
    x,test,truth=[data(n) for n in ("train_features","test_features","test_targets")]
    unit=worker.a.unit_features;cfg=config(); out=[]
    for b in budgets(stage):
        if len(order_m)<b:continue
        ids=order_m[:b]; known=y[ids]
        key=worker.study.membership_key(ids,known)
        cache=ROOT/"readout_cache"/(key+".json")
        with worker.lock(cache.with_suffix(".lock")):
            if not cache.exists():
                # A deterministic inert loader exercises the native evaluation code.
                # final.pt is independent of validation scores or labels.
                dummy=np.zeros((1,x.shape[1]),np.float32);dummy[0,0]=1
                train=np.r_[x[ids],dummy];idx=np.arange(b);valid=np.array([b])
                q=np.full((b+1,10),.1,np.float32);w=np.ones(b+1,np.float32)
                group=membership.make(q,w,np.zeros(b+1,bool),idx,known,valid,"observed_ce")
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)/"fit"
                    import torch
                    model,_=training.fit(train,10,group,q,w,valid,np.array([0]),test,cfg,path,device="cuda")
                    checkpoint=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
                    assert checkpoint["epoch"]==300
                    model.load_state_dict(checkpoint["state_dict"])
                    prediction=worker.evaluate.logits(model,unit(test)).argmax(axis=1)
                    assert prediction.shape==truth.shape
                nn,_=worker.evaluate.one_nn(unit(x[ids]),known,unit(test))
                worker.write(cache,dict(native=100*np.mean(prediction==truth),one_nn=100*np.mean(nn==truth)))
        results=t.read(cache)
        for head,acc in results.items():out.append(measure(c,b,m+"_"+head,acc,ids,known))
    if out:save(ROOT/("authors_readouts" if m=="maxherding" else "readouts")/f"{m}_{stage}_{c}.csv",out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=["heads","fit"]);p.add_argument("stage",choices=["screen","expand"]);p.add_argument("index",type=int,nargs="?")
    a=p.parse_args()
    if a.kind=="heads":heads(a.stage)
    else:readout(a.index,a.stage)
