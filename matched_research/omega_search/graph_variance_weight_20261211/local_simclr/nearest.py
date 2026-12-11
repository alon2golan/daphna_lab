import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=Path("/tmp/gv-local-simclr-20261211")
CASES=[("clean",0),("cifar100n",0),*[(fam+str(rate),draw) for fam in ("sym","asym") for rate in (20,30,40,50) for draw in (931,932)]]


def norm(x):return x/np.linalg.norm(x,axis=1,keepdims=True)


def save(p,rows):
    temp=p.with_suffix(".pending")
    with temp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    temp.replace(p)


def run():
    X=norm(np.load(DATA/"eligible.npy"));test=norm(np.load(DATA/"test.npy"));truth=np.load(DATA/"test_targets.npy")
    raw=np.load(DATA/"eligible_rows.npy");meta=json.loads((ROOT/"manifest.json").read_text())
    rows=[]
    for path in sorted((DATA/"orders").glob("*.npy")):
        method=path.stem
        subset=CASES
        if method.startswith("uherding_"):
            _,case,draw=method.split("_");subset=[(case,int(draw))];method="uherding"
        h=np.load(path);best=np.full(len(test),-np.inf);ids=np.zeros(len(test),int)
        full={c:np.load(DATA/f"observed_{c[0]}_{c[1]}.npy")[raw] for c in subset}
        for step in range(0,len(h),100):
            q=h[step:step+100];sim=X[q]@test.T
            ix=sim.argmax(0);score=sim[ix,np.arange(len(test))];use=score>best
            best[use]=score[use];ids[use]=q[ix[use]]
            for (c,s),y in full.items():
                hit=int((y[ids]==truth).sum())
                rows.append(dict(method=method,condition=c,draw=s,budget=step+100,seed=0,metric="one_nn",accuracy=100*hit/len(test),
                                 test_count=len(test),annotation_sha256=meta["labels"][f"{c}_{s}"]))
    save(ROOT/"nearest.csv",rows)


if __name__=="__main__":run()
