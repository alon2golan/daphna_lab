"""Independently verify real fits and frozen-round gains on uniformly sampled alternatives."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
from orders import DATA


def check():
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    cutoff=np.float32(np.exp(-.65**2))
    rng=np.random.default_rng(20261212)
    records=[]
    for case in ("clean","sym20","sym50","cifar100n","asym50"):
        with np.load(ROOT/"orders"/f"{case}_learned_blend.npz") as f:
            order,labels=f["local"],f["known"]
        fits={v["history"]:v for v in json.loads((ROOT/"traces"/f"{case}.json").read_text())}
        for b in (100,400,800,1300):
            choices=order[:b]
            fit=fits[b]
            first,second=np.triu_indices(b,1)
            k=kernel[np.ix_(choices,choices)][first,second]
            x=np.column_stack((k,k>cutoff)).astype(float)
            y=labels[first]==labels[second]
            centered=x-x.mean(0)
            target=y-y.mean()
            alt,_=nnls(centered,target)
            loss_difference=abs(np.sum((target-centered@alt)**2)-np.sum((target-centered@[fit["gaussian"],fit["ball"]])**2))
            assert loss_difference<1e-7
            if np.linalg.matrix_rank(centered)==2:
                np.testing.assert_allclose(alt,[fit["gaussian"],fit["ball"]],atol=2e-9,rtol=1e-9)
            ratio=fit["ball_ratio"]
            raw=np.zeros(len(kernel))
            for i in range(0,b,25):
                np.maximum(raw,kernel[choices[i:i+25]].max(0),out=raw)
            open_target=raw<=cutoff
            prefix_mixed=(1-ratio)*raw+ratio*(~open_target)
            pick=order[b]
            panel=np.r_[pick,rng.choice(np.setdiff1d(np.arange(len(kernel)),order[:b+1]),size=99,replace=False)]
            slab=np.asarray(kernel[panel],dtype=float)
            hard=slab>cutoff
            gaussian_gain=np.sum(np.maximum(slab-raw,0),axis=1)
            ball_gain=np.sum(hard & open_target,axis=1)
            algebra=(1-ratio)*gaussian_gain+ratio*ball_gain
            mixed_direct=np.sum(np.maximum((1-ratio)*slab+ratio*hard-prefix_mixed,0),axis=1)
            err=float(np.max(np.abs(mixed_direct-algebra)))
            assert err<1e-9 and mixed_direct[0]>=max(mixed_direct)-1e-9
            records.append(dict(condition=case,history=b,inside=fit["inside"],sampled_alternatives=99,
                chosen=int(pick),ball_ratio=ratio,dense_gain=mixed_direct[0],
                highest_alternative=mixed_direct[1:].max(),max_formula_error=err,regression_sse_difference=loss_difference))
    pd.DataFrame(records).to_csv(ROOT/"real_formula_checks.csv",index=False,float_format="%.12g")
    print("Verified 20 independent real NNLS fits and mixed gains on 2,000 candidate rows.")


if __name__=="__main__":
    check()
