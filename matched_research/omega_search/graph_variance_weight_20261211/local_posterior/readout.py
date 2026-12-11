"""Score the locked selections with the original bank-specific readouts."""
import argparse
import csv
import importlib.util
import json
import os
import sys
import tempfile
import numpy as np
import torch
from pathlib import Path
from orders import ROOT, PARENT, CACHE, CIF, STL, BUDGETS, ARMS, inputs, sha
WT=Path(os.environ.get("CIFAR_NATIVE_SOURCE",Path.home()/".codex/worktrees/cifar100-herding-20261119/daphna_lab"))
sys.path.insert(0,str(WT))
from deep_al.vast_noisy.herding20261119 import evaluate, study
from deep_al.vast_noisy.submission20261019 import adapters, membership, training

def save(path,items):
    tmp=path.with_suffix(".pending")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0])); writer.writeheader(); writer.writerows(items)
    tmp.replace(path)

def unit(x):
    return x / np.linalg.norm(x,axis=1,keepdims=True)

def stl_native():
    path=PARENT/"portable_stl"
    sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location("stl_native",path/"native.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def cif_fit(h,observed,x,test,tz,truth,cfg,val,vy):
    b=len(h)
    feats=np.r_[x[h],val]; q=np.full((len(feats),100),.01,np.float32)
    coeff=np.ones(len(feats),np.float32); valid=np.arange(b,len(feats))
    group=membership.make(q,coeff,np.zeros(len(feats),bool),np.arange(b),observed,valid,"observed_ce")
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        model,history=training.fit(feats,100,group,q,coeff,valid,vy,test,cfg,Path(td)/"fit",device="cpu")
        pred=evaluate.logits(model,tz,device="cpu").argmax(1)
    return dict(accuracy=100*np.mean(truth==pred),best_epoch=history["best_epoch"])

def evaluate_orders(bank,stage):
    threads=2 if stage=="native" and bank=="local_simclr" else 1
    torch.set_num_threads(threads)
    if bank=="portable_stl":torch.set_num_interop_threads(1)
    assert torch.get_num_threads()==threads
    x,test,truth,conditions,rows,C,physical=inputs(bank)
    z=unit(x);tz=unit(test)
    directory=CACHE/bank
    cache=directory/("native_cache" if bank=="portable_stl" else "native_cache_cpu2");cache.mkdir(exist_ok=True)
    audit=json.loads((ROOT/bank/"audit.json").read_text())
    if stage=="native":
        policy=dict(device="cpu",torch_version=str(torch.__version__),intra_op_threads=torch.get_num_threads(),
                    inter_op_threads=torch.get_num_interop_threads(),epochs=300,arms=[*ARMS,"posterior_unit"],
                    data_loader_workers=0,seed=0)
        (ROOT/bank/"native_policy.json").write_text(json.dumps(policy,indent=2))
        if C==100:
            val=np.load(CIF/"validation.npy")
            vy=np.load(CIF/"train_targets.npy")[np.load(CIF/"validation_rows.npy")]
            cfg=adapters.configuration(dataset="cifar100",epochs=300,seed=0,workers=0)
        else:
            stl=stl_native();cfg=stl.config()
    # The frozen full test-to-pool similarity never enters a selection function.
    if stage=="nearest":sim=z@tz.T
    out=[]
    for (c,s),(y,digest) in conditions.items():
        for method in (*ARMS,"posterior_unit"):
            fname=method if method in ("posterior_unit","posterior_count") else f"{method}_{c}_{s}"
            path=directory/(fname+".npy")
            assert sha(path)==audit["orders"][fname]
            order=np.load(path);np.testing.assert_array_equal(order[:100],physical[:100])
            best=np.full(len(test),-np.inf);ids=np.zeros(len(test),int)
            for b in BUDGETS if stage=="nearest" else (100,400,800,1400):
                h=order[:b]; known=y[h]; key=study.membership_key(rows[h],known)
                if stage=="nearest":
                    q=h[-100:]; scores=sim[q]; where=scores.argmax(0); score=scores[where,np.arange(len(test))]
                    update=score>best;ids[update]=q[where[update]];best[update]=score[update]
                    acc=100*np.mean(y[ids]==truth)
                else:
                    cached=(CIF/"native_cache" if C==100 else STL/"native")/(key+".json")
                    if not cached.exists():cached=cache/(key+".json")
                    if not cached.exists():
                        item=(cif_fit(h,known,x,test,tz,truth,cfg,val,vy) if C==100 else stl.train_one(h,known,x,test,tz,truth,cfg))
                        tmp=cached.with_suffix(".tmp");tmp.write_text(json.dumps(item));tmp.replace(cached)
                    acc=json.loads(cached.read_text())["accuracy"]
                out.append(dict(method=method,condition=c,draw=s,seed=0,budget=b,metric="one_nn" if stage=="nearest" else "mlp",
                                annotation_sha256=digest,test_count=len(test),membership_sha256=key,accuracy=acc))
                if stage=="native":save(ROOT/bank/"native.csv",out)
        print(stage,bank,c,s,len(out),flush=True)
    save(ROOT/bank/(stage+".csv"),out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("stage",choices=["nearest","native"])
    a=p.parse_args();evaluate_orders(a.bank,a.stage)
