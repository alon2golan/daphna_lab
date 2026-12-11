"""Limit the influence of rejected observations to one vote per observed class."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
TRANSFER=Path("/cs/labs/daphna/tomn/projects/prototype_transfer_20261211")
sys.path.insert(0,str(TRANSFER))
METHODS=("local_kept","all_observations","fallback_only","one_rejected_mean")


def predict(x,held,ids,ys,keep,unit):
    classes,inverse=np.unique(ys,return_inverse=True)
    kept=np.zeros((len(classes),x.shape[1]),np.float64)
    rejected=np.zeros_like(kept)
    np.add.at(kept,inverse[keep],x[ids[keep]])
    np.add.at(rejected,inverse[~keep],x[ids[~keep]])
    nk=np.bincount(inverse[keep],minlength=len(classes))
    nr=np.bincount(inverse[~keep],minlength=len(classes))
    sums=(kept,kept+rejected,np.where(nk[:,None]>0,kept,rejected),
          kept+rejected/np.maximum(nr,1)[:,None])
    result={}
    for m,s in zip(METHODS,sums):
        valid=nk>0 if m=="local_kept" else nk+nr>0
        if valid.any():
            result[m]=classes[valid][(held@unit(s[valid]).T).argmax(axis=1)]
    return result


def selftest(unit):
    x=np.array([[1.,0.],[.8,.6],[0.,1.],[-.2,1.]])
    y=np.array([0,0,1,1]); ids=np.arange(4)
    keep=np.ones(4,bool)
    all_kept=predict(x,x,ids,y,keep,unit)
    assert all(np.array_equal(s,all_kept["all_observations"]) for s in all_kept.values())
    all_rej=predict(x,x,ids,y,~keep,unit)
    assert set(all_rej)==set(METHODS)-{"local_kept"}
    assert all(np.array_equal(s,all_kept["all_observations"]) for s in all_rej.values())


def geometry(bank,view,frozen):
    import transfer as t
    g=TRANSFER/"confirmation"/bank/"geometry"
    if (g/"manifest.json").is_file():
        manifest=t.read(g/"manifest.json")
        assert manifest["bank"]==bank and manifest["neighbor_hash"]==t.read(TRANSFER/bank/"audit.json")["raw_neighbor_order_sha256"]
        for f in ("local_train.npy","local_test.npy"):
            assert t.sha(g/f)==manifest["files"][f]
        return (np.load(g/"local_train.npy",mmap_mode="r"),np.load(g/"local_test.npy",mmap_mode="r"),
                dict(geometry="frozen",files={n:manifest["files"][n] for n in ("local_train.npy","local_test.npy")},neighbor_hash=manifest["neighbor_hash"]))
    x=np.load(view/"train_features.npy",mmap_mode="r")
    test=np.load(view/"test_features.npy",mmap_mode="r")
    n=t.neighbors(x)
    digest=hashlib.sha256(n.astype("<i4").tobytes()).hexdigest()
    assert digest==t.read(TRANSFER/bank/"audit.json")["raw_neighbor_order_sha256"]
    unit=frozen["unit"]
    z,v=unit(x),unit(test)
    center=z.mean(axis=0,dtype=np.float64)
    a,b=frozen["transform"](z,v,n)
    train,test=unit(a-center).astype(np.float32),unit(b-center).astype(np.float32)
    return train,test,dict(geometry="recomputed_original",neighbor_hash=digest)


def run(bank):
    import transfer as t
    folder=ROOT/bank
    frozen=t.original(False)
    selftest(frozen["unit"])
    history,src,view,eligible,annotations,obs,truth=t.archive(bank)
    train,test,audit=geometry(bank,view,frozen)
    assert len(train)==len(eligible) and len(test)==len(truth)
    with (TRANSFER/bank/"accuracy.csv").open() as f:
        archive={(r["condition"],int(r["budget"])):r for r in csv.DictReader(f)}
    output=[]
    for case,(_,digest) in annotations.items():
        fitted=t.historical(history,src,bank,case,"npc",eligible,obs[case],digest)
        for b in t.BUDGETS:
            key=history/case/"npc"/"fits"/f"{b:05d}"/"fit_inputs.npz"
            old=archive[case,b]
            record=fitted[b][2]
            assert t.sha(key)==old["source_fit_inputs_sha256"]==record["fit_inputs_sha256"]
            with np.load(key) as f:
                ids,ys,keep=(f[k] for k in ("acquired_indices","observed_labels","base_keep"))
            np.testing.assert_array_equal(ys,obs[case][ids])
            pred=predict(train,test,ids,ys,keep,frozen["unit"])
            assert hashlib.sha256(pred["local_kept"].astype("<i8").tobytes()).hexdigest()==old["local_prediction_sha256"]
            k,n=len(np.unique(ys[keep])),len(np.unique(ys))
            output.append(dict(bank=bank,condition=case,budget=b,seed=0,annotation_sha256=digest,
                source_fit_inputs_sha256=record["fit_inputs_sha256"],test_count=len(truth),kept=int(keep.sum()),
                represented_kept=k,represented_all=n,restored_classes=n-k,
                **{m:100*np.mean(p==truth) for m,p in pred.items()}))
        with (folder/"pending.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n"); w.writeheader();w.writerows(output)
        (folder/"pending.csv").replace(folder/"accuracy.csv")
    audit.update(bank=bank,pins=t.PINS,kept_prediction_replays=len(output),eligible=len(eligible),test=len(truth))
    (folder/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=["byol","simclr","imagenet50"])
    run(p.parse_args().bank)
