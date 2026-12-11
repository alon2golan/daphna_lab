"""Use the original lab's 300-epoch classifier and native full-pool margin with only a device binding."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from nearest import ROOT,DATA,CASES,norm,save
WT=Path(os.environ.get("CIFAR_NATIVE_SOURCE",Path.home()/".codex/worktrees/cifar100-herding-20261119/daphna_lab"))
sys.path.insert(0,str(WT))
from deep_al.vast_noisy.herding20261119 import evaluate,study
from deep_al.vast_noisy.submission20261019 import adapters,membership,training
sys.path.insert(0,str(ROOT.parent))
import selector


def config():
    torch.set_num_threads(2)
    return adapters.configuration(dataset="cifar100",epochs=300,seed=0,workers=0)


def uorders():
    cfg=config();raw=np.load(DATA/"eligible.npy");z=norm(raw)
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    rows=np.load(DATA/"eligible_rows.npy")
    device="cpu"
    src=inspect.getsource(evaluate.calibrated_margin)
    ctx=dict(evaluate.__dict__)
    ctx["logits"]=lambda model,features:evaluate.logits(model,features,device=device)
    exec(compile(src.replace('"cuda"',repr(device)),str(inspect.getfile(evaluate.calibrated_margin)),"exec"),ctx)
    common=np.load(DATA/"orders/maxherding.npy")[:100]
    for c,s in CASES:
        target=DATA/"orders"/f"uherding_{c}_{s}.npy"
        if target.exists():continue
        obs=np.load(DATA/f"observed_{c}_{s}.npy")[rows]
        selected=common.copy();covered=kernel[common].max(axis=0).astype(float);edges=selector.positive_edges(kernel,covered)
        state=DATA/f"ustate_{c}_{s}.npy"
        if state.exists():
            selected=np.load(state);covered=kernel[selected].max(axis=0).astype(float)
        while len(selected)<1400:
            with tempfile.TemporaryDirectory(dir=DATA) as td:
                w,_=ctx["calibrated_margin"](raw,z,selected,obs[selected],cfg,Path(td)/"fit")
            picks=selector.gaussian_batch(edges,covered,selected,w,100)
            selected=np.r_[selected,picks]
            tmp=state.with_suffix(".pending.npy");np.save(tmp,selected);tmp.replace(state)
        np.save(target,selected)
        print("Complete U order",c,s,flush=True)


def evaluate_all():
    cfg=config();x=np.load(DATA/"eligible.npy");ids=np.load(DATA/"eligible_rows.npy")
    val=np.load(DATA/"validation.npy");vy=np.load(DATA/"train_targets.npy")[np.load(DATA/"validation_rows.npy")]
    test=np.load(DATA/"test.npy");truth=np.load(DATA/"test_targets.npy");tz=norm(test)
    meta=json.loads((ROOT/"manifest.json").read_text())
    methods=["maxherding","gv_maxherding","probcover","gv_probcover","direct_vopt","uherding"]
    cache=DATA/"native_cache";cache.mkdir(exist_ok=True)
    out=ROOT/"native"
    out.mkdir(exist_ok=True)
    for c,s in CASES:
        y=np.load(DATA/f"observed_{c}_{s}.npy")[ids]
        for b in (100,400,800,1400):
            for method in methods:
                path=DATA/"orders"/((method+f"_{c}_{s}" if method=="uherding" else method)+".npy")
                if not path.exists():continue
                h=np.load(path)[:b]
                if len(h)!=b:continue
                file=out/f"{c}_{s}_{b}_{method}.json"
                if file.exists():continue
                observed=y[h];key=study.membership_key(ids[h],observed)
                f=cache/(key+".json")
                if not f.exists():
                    features=np.r_[x[h],val];q=np.full((len(features),100),.01,np.float32);conf=np.ones(len(features),np.float32)
                    vi=np.arange(b,len(features));group=membership.make(q,conf,np.zeros(len(features),bool),np.arange(b),observed,vi,"observed_ce")
                    with tempfile.TemporaryDirectory(dir=DATA) as td:
                        model,hist=training.fit(features,100,group,q,conf,vi,vy,test,cfg,Path(td)/"fit",device="cpu")
                        pred=evaluate.logits(model,tz,device="cpu").argmax(1)
                    f.write_text(json.dumps(dict(accuracy=100*np.mean(pred==truth),best_epoch=hist["best_epoch"])))
                record=dict(method=method,condition=c,draw=s,budget=b,seed=0,metric="mlp",test_count=len(truth),
                            annotation_sha256=meta["labels"][f"{c}_{s}"],membership_key=key,**json.loads(f.read_text()))
                tmp=file.with_suffix(".pending");tmp.write_text(json.dumps(record));tmp.replace(file)
                save(ROOT/"native.csv",[json.loads(v.read_text()) for v in sorted(out.glob("*.json"))])
                print(method,c,s,b,record["accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["uorders","fit"]);a=p.parse_args()
    (uorders if a.stage=="uorders" else evaluate_all)()
