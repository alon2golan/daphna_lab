"""Read the same purchased-label memberships with the bank's original native and raw 1NN heads."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType

import numpy as np
import pandas as pd
import torch

from orders import HERE,METHODS,digest

HEAD=(100,400,800,1400)


def save(rows,file):
    partial=file.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(partial,index=False,float_format="%.6f")
    partial.replace(file)


def cifar_inputs(base):
    import nearest
    meta=json.loads((base/"manifest.json").read_text())
    data=nearest.DATA
    for name,h in meta["files"].items(): assert digest(data/(name+".npy"))==h
    np.testing.assert_array_equal(np.load(data/"train_targets.npy"),np.load(data/"human/clean.npy"))
    assert digest(data/"human/human.npy")==meta["human"]["human_sha256"]
    raw,test,rows,val,truth=[np.load(data/(name+".npy")) for name in ("eligible","test","eligible_rows","validation","test_targets")]
    vy=np.load(data/"train_targets.npy")[np.load(data/"validation_rows.npy")]
    cases=[]
    for c,draw in nearest.CASES:
        p=data/f"observed_{c}_{draw}.npy";h=meta["labels"][f"{c}_{draw}"]
        assert digest(p)==h
        cases.append((c,draw,np.load(p)[rows],h))
    return raw,test,rows,truth,cases,(val,vy),data/"native_cache"


def stl_inputs(base):
    import run as stl
    data=stl.DATA; meta=json.loads((base/"bank_audit.json").read_text())
    for k,h in meta["feature_hashes"].items(): assert digest(data/(k+".npy"))==h
    raw,test,truth=[np.load(data/(k+".npy")) for k in ("train_features","test_features","test_targets")]
    cases=[]
    for c in stl.CASES:
        y,h=stl.vector(c)
        cases.append((c.split("_")[0],-1 if c=="clean" else int(c.split("draw")[1]),y,h))
    return raw,test,np.arange(len(raw)),truth,cases,None,stl.CACHE/"native"


def cifar_neighbors(x,test,seq):
    result={};best=np.full(len(test),-np.inf);ids=np.zeros(len(test),int)
    for start in range(0,len(seq),100):
        q=seq[start:start+100];sim=x[q]@test.T;nearest=sim.argmax(0)
        score=sim[nearest,np.arange(len(test))];use=score>best
        best[use]=score[use];ids[use]=q[nearest[use]];result[start+100]=ids.copy()
    return result


def cifar_head(native,found,labels,raw,test,ztest,truth,cfg,validation,folder):
    val,vy=validation
    features=np.r_[raw[found],val]
    q=np.full((len(features),100),.01,np.float32);conf=np.ones(len(features),np.float32)
    vi=np.arange(len(found),len(features))
    group=native.membership.make(q,conf,np.zeros(len(features),bool),np.arange(len(found)),labels,vi,"observed_ce")
    with tempfile.TemporaryDirectory(dir=folder) as td:
        model,hist=native.training.fit(features,100,group,q,conf,vi,vy,test,cfg,Path(td)/"fit",device="cpu")
        pred=native.evaluate.logits(model,ztest,device="cpu").argmax(1)
    return dict(accuracy=100*np.mean(pred==truth),best_epoch=hist["best_epoch"])


def main(bank,mode):
    base=HERE.parent/bank;folder=HERE/bank
    sys.path.insert(0,str(base))
    import native
    stl=bank=="portable_stl"
    if stl:
        import run
        norm=run.unit; nearest=run.nearest_predictions
        train=FunctionType(native.train_one.__code__,{**native.train_one.__globals__,"CACHE":folder})
    else:
        from nearest import norm
        nearest=cifar_neighbors
    inputs=(stl_inputs if stl else cifar_inputs)(base)
    raw,test,ids,truth,cases,validation,matched_cache=inputs
    normtest=norm(test)
    proof=json.loads((folder/"audit.json").read_text())["orders"]
    sequences={}
    for method in METHODS:
        path=folder/"orders"/(method+".npy")
        assert digest(path)==proof[method]["order_sha256"]
        sequences[method]=np.load(path)
    output=[]
    if mode=="nearest":
        for method,seq in sequences.items():
            gallery=nearest(norm(raw),normtest,seq)
            for c,draw,y,h in cases:
                for b,index in gallery.items():
                    key=native.study.membership_key(ids[seq[:b]],y[seq[:b]])
                    output.append(dict(method=method,condition=c,draw=draw,budget=b,seed=0,metric="one_nn",
                                       test_count=len(truth),annotation_sha256=h,membership_sha256=key,accuracy=100*np.mean(y[index]==truth)))
        save(output,folder/"nearest.csv")
        print(bank,len(output),"raw cosine cells",flush=True)
        return
    cfg=native.config();torch.set_num_threads(1 if stl else 2);torch.set_num_interop_threads(1)
    own=folder/"cache";own.mkdir(exist_ok=True)
    for c,draw,y,h in cases:
        for b in HEAD:
            for method,sequence in sequences.items():
                if len(sequence)<b: continue
                q=sequence[:b];known=y[q];key=native.study.membership_key(ids[q],known)
                old=matched_cache/(key+".json");cached=own/(key+".json")
                if old.exists() or cached.exists():
                    result=json.loads((old if old.exists() else cached).read_text())
                else:
                    result=(train(q,known,raw,test,normtest,truth,cfg) if stl else
                        cifar_head(native,q,known,raw,test,normtest,truth,cfg,validation,folder))
                    pending=cached.with_suffix(".pending");pending.write_text(json.dumps(result));pending.replace(cached)
                output.append(dict(method=method,condition=c,draw=draw,budget=b,seed=0,metric="mlp",test_count=len(truth),
                                   annotation_sha256=h,membership_sha256=key,accuracy=result["accuracy"]))
            save(output,folder/"native.csv")
        print(bank,c,draw,len(output),"native head cells",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank",choices=("local_simclr","portable_stl"));p.add_argument("mode",choices=("nearest","native"))
    a=p.parse_args();main(a.bank,a.mode)
