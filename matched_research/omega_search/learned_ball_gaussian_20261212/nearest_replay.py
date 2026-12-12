"""Independent batchwise nearest-neighbor replay, with identical geometry shared across noise draws."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
from orders import DATA,FULL,CASES,checked_inputs


def replay():
    rows,conditions=checked_inputs()
    ref=pd.read_csv(FULL/"nearest.csv")
    ref=ref[ref.method.isin(["maxherding","probcover","uherding"])]
    best=ref.groupby(["condition","budget"]).accuracy.max()
    x=np.load(DATA/"eligible.npy")
    test=np.load(DATA/"test.npy")
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    test/=np.linalg.norm(test,axis=1,keepdims=True)
    test_y=np.load(DATA/"test_targets.npy")
    columns=np.arange(len(test))
    records=[]
    batch_cache={}
    for case in CASES:
        draw,digest,labels=conditions[case]
        assert ref.loc[ref.condition.eq(case),"annotation_sha256"].eq(digest).all()
        for method in ("learned_blend","half_blend"):
            with np.load(ROOT/"orders"/f"{case}_{method}.npz") as f:
                order=f["local"]
                np.testing.assert_array_equal(f["rows"],rows[order])
            largest=np.full(len(test),-np.inf)
            winner=np.zeros(len(test),int)
            for b in range(100,1401,100):
                batch=order[b-100:b]
                key=batch.tobytes()
                if key not in batch_cache:
                    sim=x[batch]@test.T
                    arg=sim.argmax(0)
                    batch_cache[key]=(sim[arg,columns].copy(),batch[arg])
                score,local=batch_cache[key]
                update=score>largest
                largest[update]=score[update]
                winner[update]=local[update]
                accuracy=100*np.mean(labels[winner]==test_y)
                core=best.loc[(case,b)]
                records.append(dict(condition=case,draw=draw,method=method,budget=b,accuracy=accuracy,
                                    best_core=core,delta_pp=round(accuracy-core,6)))
    tab=pd.DataFrame(records)
    tab.to_csv(ROOT/"nearest_replay.csv",index=False,float_format="%.6f")
    print(tab[tab.method.eq("learned_blend")].groupby("condition").delta_pp.agg(
        wins=lambda x:(x>0).sum(),mean="mean").to_string())


if __name__=="__main__":
    replay()
