"""Replay each verified acquisition on the raw and covariance readouts."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
P=Path("/cs/labs/daphna/tomn/projects")
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
METHODS=("maxherding","uherding","probcover")
BUDGETS=tuple(range(100,2001,100))


def vote(y):
    # Columns are ranked nearest first. argmax returns the first tied voter.
    assert y.ndim==2 and y.shape[1]==5
    counts=(y[:,:,None]==y[:,None,:]).sum(axis=-1)
    return y[np.arange(len(y)),counts.argmax(axis=1)]


def prefixes(train,test,ids):
    # Keep the previous five and rank the next 100 in acquisition order.
    sim=np.concatenate([block @ train[ids].T for block in np.array_split(test,5)])
    k=np.empty((len(test),0),dtype=int)
    out={}
    assert len(ids)>0 and len(ids)%100==0
    for b in range(100,len(ids)+1,100):
        candidates=np.column_stack((k,np.broadcast_to(np.arange(b-100,b),(len(test),100))))
        scores=np.take_along_axis(sim,candidates,axis=1)
        ix=np.argsort(-scores,axis=1,kind="stable")[:,:5]
        k=np.take_along_axis(candidates,ix,axis=1)
        out[b]=k
        np.testing.assert_array_equal(k[:9],np.argsort(-sim[:9,:b],axis=1,kind="stable")[:,:5])
    return out


def write(dest,rows):
    temp=dest.with_suffix(".pending")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    temp.replace(dest)


def archive(bank):
    sys.path.insert(0,str(P/"prototype_maxherding_20261211"))
    from maxhead import membership,t
    assert t.sha(Path(t.__file__))=="92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7"
    assert bank in ("barlow","moco","byol","simclr")
    t.CASES=CASES
    _,src,view,eligible,ann,obs,truth=t.archive(bank)
    return t,membership,src,view,eligible,ann,obs,truth


def run(bank,calibrated=False):
    t,membership,src,view,eligible,ann,obs,truth=archive(bank)
    out=HERE/bank
    out.mkdir(exist_ok=True)
    train=np.load(view/"train_features.npy",mmap_mode="r")
    test=np.load(view/"test_features.npy",mmap_mode="r")
    frozen=t.original(False)
    z,v=frozen["unit"](train),frozen["unit"](test)
    if calibrated:
        audit=t.read(out/"readout_audit.json")
        assert (audit["features"],audit["test"])==(t.sha(view/"train_features.npy"),t.sha(view/"test_features.npy"))
        maps={}
        for head in ("local","global"):
            paths=[out/f"{head}_{key}.npy" for key in ("train","test")]
            for p in paths:
                assert t.sha(p)==audit["maps"][p.name]
            maps[head]=tuple(np.load(p,mmap_mode="r") for p in paths)
        methods=("pc_calibrated",)
        radius=t.read(out/"calibration.json")["radius"]
        dest=out/"calibrated.csv"
    else:
        near=t.neighbors(train)
        maps=frozen["feature_banks"](train,test,near)
        hashes={}
        for head in ("local","global"):
            for key,array in zip(("train","test"),maps[head]):
                p=out/f"{head}_{key}.npy"
                np.save(p,array)
                hashes[p.name]=t.sha(p)
        audit=dict(bank=bank,features=t.sha(view/"train_features.npy"),test=t.sha(view/"test_features.npy"),
            test_labels=t.sha(view/"test_targets.npy"),eligible=t.sha(src/"inputs/eligible.npy"),maps=hashes,
            neighbor_order=hashlib.sha256(near.astype("<i4").tobytes()).hexdigest(),code=t.PINS,
            annotations={c:ann[c][1] for c in CASES})
        (out/"readout_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
        methods=METHODS
        radius=.65
        dest=out/"primary.csv"
    records=[]
    for method in methods:
        for case in CASES:
            if method=="uherding" or case=="clean":
                path=(out/"pc_calibrated.npz" if calibrated else
                    src/"orders"/(case if method=="uherding" else "geometry")/(method+".npz"))
                with np.load(path,allow_pickle=False) as h:
                    ids=h["local"]
                    assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(eligible)
                    np.testing.assert_array_equal(eligible[ids],h["rows"])
                    if method=="uherding":
                        np.testing.assert_array_equal(obs[case][ids],h["known"])
                nearest=prefixes(z,v,ids)
            observed=obs[case][ids]
            for b in BUDGETS:
                labels=observed[:b]
                nn=labels[nearest[b]]
                row=dict(bank=bank,method=method,condition=case,budget=b,seed=0,
                    membership_key=membership(eligible[ids[:b]],labels),annotation_sha256=ann[case][1],
                    fitted_count=b,test_count=len(truth),radius=radius if method in ("probcover","pc_calibrated") else "",
                    five_nn=100*np.mean(vote(nn)==truth),raw_one_nn=100*np.mean(nn[:,0]==truth))
                for head in ("local","global"):
                    y=frozen["predict"](*maps[head],ids[:b],labels)
                    row[head]=100*np.mean(y==truth)
                records.append(row)
            write(dest,records)
            print(bank,method,case,len(records),flush=True)


if __name__=="__main__":
    run(sys.argv[1],"--calibrated" in sys.argv)
