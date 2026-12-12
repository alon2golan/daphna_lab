"""Prospective same-label prediction for the next 100, separate from acquisition and gate."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
from orders import CASES, DATA


def check():
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    cutoff=np.float32(np.exp(-.65**2))
    records=[]
    for case in CASES:
        with np.load(ROOT/"orders"/f"{case}_learned_blend.npz") as f:
            order,y=f["local"],f["known"]
        for fit in json.loads((ROOT/"traces"/f"{case}.json").read_text()):
            n=fit["history"]
            a,b=np.triu_indices(n,1)
            inside=order[:n]
            x=kernel[np.ix_(inside,inside)][a,b].astype(float)
            true=(y[a]==y[b])
            xbar,ybar=x.mean(),true.mean()
            x-=xbar
            slope=max(0.,float((x@(true.astype(float)-ybar))/(x@x)))
            new=order[n:n+100]
            k=kernel[np.ix_(new,inside)].astype(float)
            ball=k>cutoff
            agree=y[n:n+100,None]==y[None,:n]
            learned=np.clip(fit["intercept"]+fit["gaussian"]*k+fit["ball"]*ball,0,1)
            gaussian=np.clip(ybar+slope*(k-xbar),0,1)
            scores={"learned_sq":(learned-agree)**2,"gaussian_only_sq":(gaussian-agree)**2,
                    "constant_sq":(ybar-agree)**2}
            for group,mask in (("all",np.ones_like(ball)),("inside_radius",ball)):
                if mask.any():
                    records.append(dict(condition=case,history=n,scope=group,pairs=int(mask.sum()),
                        agreements=int(np.sum(agree & mask)),**{name:float(ss[mask].sum()) for name,ss in scores.items()}))
    out=pd.DataFrame(records)
    out.to_csv(ROOT/"next_batch_pairs.csv",index=False,float_format="%.12g")
    agg=out.groupby(["condition","scope"])[["pairs","agreements","learned_sq","gaussian_only_sq","constant_sq"]].sum()
    for name in ("learned","gaussian_only","constant"):
        agg[name+"_brier"]=agg[name+"_sq"]/agg.pairs
    agg["learned_minus_gaussian"]=agg.learned_brier-agg.gaussian_only_brier
    agg.to_csv(ROOT/"pair_prediction.csv",float_format="%.12g")
    print(agg[["pairs","learned_minus_gaussian"]].to_string())


if __name__=="__main__":
    check()
