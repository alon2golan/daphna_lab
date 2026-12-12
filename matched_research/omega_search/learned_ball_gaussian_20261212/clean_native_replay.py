"""Fresh high-budget replay of the original native classifier on the clean learned order."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
import score as native_runner
from orders import DATA,checked_inputs


def replay():
    ids, conditions=checked_inputs()
    x=np.load(DATA/"eligible.npy")
    validation=np.load(DATA/"validation.npy")
    vy=np.load(DATA/"train_targets.npy")[np.load(DATA/"validation_rows.npy")]
    test=np.load(DATA/"test.npy")
    truth=np.load(DATA/"test_targets.npy")
    _,digest,y=conditions["clean"]
    cfg=native_runner.config()
    with np.load(ROOT/"orders/clean_learned_blend.npz") as f:
        order=f["local"]
        np.testing.assert_array_equal(f["known"],y[order])
    out=[]
    for b in (800,1400):
        selected=order[:b]
        acc=native_runner.native_score(selected,y[selected],x,validation,vy,test,truth,cfg)
        membership=native_runner.native.study.membership_key(ids[selected],y[selected])
        out.append(dict(condition="clean",method="learned_blend",budget=b,annotation_sha256=digest,
                        metric="mlp",membership_key=membership,accuracy=acc))
        pd.DataFrame(out).to_csv(ROOT/"clean_native_replay.csv",index=False,float_format="%.6f")
        print(b,acc,flush=True)


if __name__=="__main__":
    replay()
