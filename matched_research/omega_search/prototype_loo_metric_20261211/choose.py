import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
MAX=P/"prototype_maxherding_20261211"
sys.path.insert(0,str(MAX))
from maxhead import t, PROTO, membership, write_csv

# This helper loads the same read-only dataset and official annotation vectors as the diffusion check.
sys.path.insert(0,str(P/"prototype_diffusion_control_20261211"))
from diffusion import inputs


def leave_one_out(features, labels):
    classes,inverse,counts=np.unique(labels,return_inverse=True,return_counts=True)
    sums=np.zeros((len(classes),features.shape[1]),dtype=np.float64)
    np.add.at(sums,inverse,features)
    unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-15)
    scores=features @ unit(sums).T
    own_remaining=sums[inverse]-features
    scores[np.arange(len(labels)),inverse]=np.einsum("ij,ij->i",features,unit(own_remaining))
    scores[np.arange(len(labels))[counts[inverse]==1],inverse[counts[inverse]==1]]=-np.inf
    return classes[scores.argmax(axis=1)]


def score(bank):
    x,test,truth,eligible,order,cases=inputs(bank)
    frozen=t.original(False)
    if bank=="stl10":
        geom=frozen["feature_banks"](x,test,t.neighbors(x))
    else:
        folder=MAX/bank/"geometry" if bank=="imagenet50" else PROTO/"confirmation"/bank/"geometry"
        cert=t.read(folder/"manifest.json")["files"]
        geom={}
        for head in ("global","local"):
            files=[folder/f"{head}_{kind}.npy" for kind in ("train","test")]
            for p in files:assert t.sha(p)==cert[p.name]
            geom[head]=tuple(np.load(p,mmap_mode="r") for p in files)
    rows=[]
    for draw,c,y,sha,_ in cases:
        budgets=(100,400,800,1400) if bank=="stl10" and c=="clean" else range(100,1401,100)
        for b in budgets:
            ids=order[:b];labels=y[ids]
            counts={};accuracies={}
            for head in ("global","local"):
                a,v=geom[head]
                heldout=leave_one_out(a[ids],labels)
                if not rows:
                    for i in (0,b//2,b-1):
                        keep=np.arange(b)!=i
                        pred=frozen["predict"](a,a[ids[i:i+1]],ids[keep],labels[keep])
                        assert pred.item()==heldout[i]
                counts[head]=int(np.sum(heldout==labels))
                pred=frozen["predict"](a,v,ids,labels)
                accuracies[head]=100*np.mean(pred==truth)
            chosen="local" if counts["local"]>counts["global"] else "global"
            rows.append(dict(bank=bank,draw=draw,condition=c,budget=b,seed=0,annotation_sha256=sha,
                             membership_key=membership(eligible[ids],labels),test_count=len(truth),
                             local_loo_correct=counts["local"],global_loo_correct=counts["global"],chosen=chosen,
                             local=accuracies["local"],global_accuracy=accuracies["global"],accuracy=accuracies[chosen]))
    dest=ROOT/bank;dest.mkdir(exist_ok=True)
    write_csv(dest/"accuracy.csv",rows)


if __name__=="__main__":
    score(sys.argv[1])
