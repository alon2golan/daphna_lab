"""Use the archived STL final-epoch readout and same compute backend in all arms."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from run import BUDGETS, CACHE, CASES, DATA, ROOT, summarize, unit, vector
sys.path.insert(0,str(Path(os.environ.get("CIFAR_NATIVE_SOURCE",Path.home()/".codex/worktrees/cifar100-herding-20261119/daphna_lab"))))
from deep_al.vast_noisy.herding20261119 import evaluate, study
from deep_al.vast_noisy.submission20261019 import adapters, membership, training

CHECKS=(100,400,800,1400)
ORDER=("maxherding","spectral_max","probcover","spectral_pc","spectral_direct")


def config():
    cfg=adapters.configuration(dataset="cifar100",epochs=300,seed=0,workers=0)
    cfg.defrost()
    cfg.MODEL.NUM_CLASSES=10
    cfg.MODEL.FEATURE_DIM=512
    return cfg


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=config()
    raw=np.load(DATA/"train_features.npy")
    test=np.load(DATA/"test_features.npy")
    truth=np.load(DATA/"test_targets.npy")
    ztest=unit(test)
    scores=[]
    for c in CASES:
        observed,annotation=vector(c)
        for b in CHECKS:
            for m in ORDER:
                seq=np.load(CACHE/"orders"/(m+".npy"))
                if len(seq)<b: continue
                ids=seq[:b]
                known=observed[ids]
                key=study.membership_key(ids,known)
                final=cached_fit(ids,known,raw,test,ztest,truth,cfg)
                scores.append(dict(method=m,condition=c.split("_")[0],draw=-1 if c=="clean" else int(c.split("draw")[1]),
                                   seed=0,budget=b,metric="mlp",annotation_sha256=annotation,test_count=len(truth),
                                   membership_sha256=key,accuracy=final["accuracy"]))
            temp=ROOT/"native.pending"
            df=pd.DataFrame(scores)
            df.to_csv(temp,index=False,float_format="%.6f")
            temp.replace(ROOT/"native.csv")
            print(c,b,"native results",len(scores),flush=True)
    nearest=pd.read_csv(ROOT/"accuracy.csv")
    summarize(pd.concat([nearest[nearest.metric.eq("one_nn")],pd.DataFrame(scores)],ignore_index=True))


def cached_fit(ids,known,raw,test,ztest,truth,cfg):
    assert torch.get_num_threads()==1
    directory=CACHE/"native"
    directory.mkdir(exist_ok=True)
    key=study.membership_key(ids,known)
    cache=directory/(key+".json")
    if not cache.exists():
        final=train_one(ids,known,raw,test,ztest,truth,cfg)
        temp=cache.with_suffix(".tmp")
        temp.write_text(json.dumps(final))
        temp.replace(cache)
    return json.loads(cache.read_text())


def train_one(ids,known,raw,test,ztest,truth,cfg):
    count=len(ids)
    dummy=np.zeros((1,raw.shape[1]),np.float32)
    dummy[0,0]=1
    x=np.r_[raw[ids],dummy]
    valid=np.array([count])
    soft=np.full((count+1,10),.1,np.float32)
    coeff=np.ones(count+1,np.float32)
    group=membership.make(soft,coeff,np.zeros(count+1,bool),np.arange(count),known,valid,"observed_ce")
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        dst=Path(td)/"fit"
        model,_=training.fit(x,10,group,soft,coeff,valid,np.array([0]),test,cfg,dst,device="cpu")
        checkpoint=torch.load(dst/"final.pt",map_location="cpu",weights_only=True)
        assert checkpoint["epoch"]==300
        model.load_state_dict(checkpoint["state_dict"])
        pred=evaluate.logits(model,ztest,device="cpu").argmax(axis=1)
        return dict(accuracy=100*np.mean(pred==truth),epoch=300,
                    training_source=hashlib.sha256(Path(inspect.getfile(training.fit)).read_bytes()).hexdigest())


if __name__=="__main__": main()
