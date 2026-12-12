"""Independent paired CPU check on the same native 300-epoch head as GPU scoring."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from deep_al.vast_noisy.submission20261019 import membership, training
from paired_prototypes import maxhead
from original_bank import ROOT, CASES, grid, worker, use_copied_inputs, write_rows


def run(bank,case):
    torch.set_num_threads(2)
    t=maxhead.t
    t.CASES=CASES
    _,src,view,eligible,ann,obs,test_y=t.archive(bank)
    if bank=="imagenet50":
        data=src/"inputs/bank"
        full_x,full_y=data/"train_features.npy",data/"train_targets.npy"
        valfile=src/"inputs/validation.npy"
        cfg=grid.config()
    else:
        info=t.read(src/"inputs/provenance.json")["files"]
        full_x,full_y=Path(info["train.features"]),Path(info["train.labels"])
        valfile=src/"inputs/partitions/validation_indices.npy"
        use_copied_inputs(worker.evaluate.inputs)
        _,check,cfg=worker.load_data(src,worker.checked_plan(src))
        np.testing.assert_array_equal(check,eligible)
    val=np.load(valfile)
    assert len(np.intersect1d(val,eligible))==0 and cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    vx=np.load(full_x,mmap_mode="r")[val];vy=np.load(full_y,mmap_mode="r")[val]
    x=np.load(view/"train_features.npy",mmap_mode="r")
    test=np.load(view/"test_features.npy",mmap_mode="r")
    ztest=worker.a.unit_features(test);C=cfg.MODEL.NUM_CLASSES
    source=ROOT/bank/"evaluation/orders"/case/"published_daem_margin.npz"
    with np.load(source) as h:
        proposed=h["local"]
        np.testing.assert_array_equal(h["rows"],eligible[proposed])
        np.testing.assert_array_equal(h["known"],obs[case][proposed])
    archive=ROOT.parent/"graph_variance_weight_20261211/archive_native.csv"
    with archive.open() as file:
        old={(r["method"],int(r["budget"])):r for r in csv.DictReader(file)
             if r["bank"]==bank and r["condition"]==case and r["annotation_sha256"]==ann[case][1]}
    out=ROOT/bank/"cpu_check"/f"{case}.csv"
    records=[]
    if out.exists():
        with out.open() as file:records=list(csv.DictReader(file))
    done={(r["method"],int(r["budget"])) for r in records}
    for method in ("published_daem_margin","maxherding","uherding","probcover"):
        order=proposed if method=="published_daem_margin" else maxhead.read_order(bank,src,case,method,eligible)
        for b in (800,1400):
            if (method,b) in done:continue
            ids=order[:b];labels=obs[case][ids];key=maxhead.membership(eligible[ids],labels)
            xv=np.r_[x[ids],vx]
            q=np.full((len(xv),C),1/C,np.float32);confidence=np.ones(len(xv),np.float32)
            vi=np.arange(b,len(xv))
            group=membership.make(q,confidence,np.zeros(len(xv),bool),np.arange(b),labels,vi,"observed_ce")
            with TemporaryDirectory() as d:
                trained,_=training.fit(xv,C,group,q,confidence,vi,vy,test,cfg,Path(d)/"fit",device="cpu")
                prediction=worker.evaluate.logits(trained,ztest,device="cpu").argmax(1)
            original=old.get((method,b))
            if original:assert original["membership_key"]==key
            records.append(dict(bank=bank,condition=case,seed=0,method=method,budget=b,annotation_sha256=ann[case][1],
                membership_key=key,test_count=len(test_y),accuracy=100*np.mean(prediction==test_y),
                original_gpu_accuracy=original["mlp"] if original else ""))
            write_rows(out,records)
            print(bank,case,method,b,records[-1]["accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("case");args=p.parse_args()
    run(args.bank,args.case)
