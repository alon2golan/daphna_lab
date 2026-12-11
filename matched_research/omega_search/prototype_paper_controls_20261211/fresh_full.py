"""Native full-pool classifier U-Herding, conditional on strict source prefix replay."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from split_selector import Continuation
import controls as core

BASE=Path(__file__).resolve().parent
P=BASE.parent


def setup(bank):
    src,view,eligible,ann,obs,_=core.transfer.archive(bank)[1:]
    cache=(P/"cifar100_broadcast_margin_20261129/sparse/cache" if bank=="byol" else src/"geometry/cache")
    cfg=core.grid.config() if bank=="imagenet50" else core.worker.load_data(src,core.worker.checked_plan(src))[2]
    if bank!="imagenet50":core.use_copied_inputs(core.worker.evaluate.inputs)
    raw=np.load(view/"train_features.npy");unit=core.worker.a.unit_features(raw)
    return src,cache,cfg,raw,unit,eligible,ann


def run(bank,case,root,annotations,max_budget):
    src,cache,cfg,raw,unit,eligible,arch_ann=setup(bank)
    full,h=(annotations or arch_ann)[case]
    oracle=core.worker.AcquiredOracle(full,eligible,h)
    state=Continuation(cache);local=np.load(cache/"first.npy");known=oracle.query(eligible[local])
    for b in range(200,max_budget+1,100):
        folder=root/"full_rounds"/case/f"{b:04d}";folder.mkdir(parents=True,exist_ok=True)
        hist=folder/"history.npz"
        if hist.exists():
            with np.load(hist) as d:
                np.testing.assert_array_equal(local,d["previous"])
                new=d["picked"];y=oracle.query(eligible[new]);np.testing.assert_array_equal(y,d["known"])
            for i in new:state.add(i)
        else:
            with TemporaryDirectory() as tmp:
                weights,_=core.worker.evaluate.calibrated_margin(raw,unit,local,known,cfg,Path(tmp)/"probe")
                new,_=state.query(weights)
            y=oracle.query(eligible[new]);core.save(hist,previous=local,picked=new,known=y)
        local=np.r_[local,new];known=np.r_[known,y]
    assert len(np.unique(local))==max_budget
    np.testing.assert_array_equal(known,np.load(full)[eligible[local]])
    return local,eligible[local],known


def replay(bank):
    case="sym40" if bank=="byol" else "clean"
    root=BASE/"full_replay"/bank
    local,rows,y=run(bank,case,root,None,200)
    if bank=="byol":
        file=P/"cifar100_grid_fill_20261201/trajectories/sym40_uherding/acquisitions.csv"
        data=list(csv.DictReader(file.open()))[:200]
        expected=np.array([int(x["row_index"]) for x in data]);labels=np.array([int(x["observed_annotation"]) for x in data])
    else:
        src=core.IMAGE if bank=="imagenet50" else P/"cifar100_covsplit_20261208/simclr"
        file=src/"orders/clean/uherding.npz"
        with np.load(file) as d:expected,labels=d["rows"][:200],d["known"][:200]
    if bank=="imagenet50":
        # A fresh fit may swap near-tied ranks on a different GPU. Audit that
        # behavior independently, then replay the archived calibrated head exactly.
        np.testing.assert_array_equal(np.sort(rows),np.sort(expected))
        refit_differences=np.flatnonzero(rows!=expected).tolist()
        src,cache,cfg,raw,unit,eligible,ann=setup(bank)
        prefix=np.load(cache/"first.npy")
        checkpoint=src/"orders/clean/cal_0100"
        digest=core.transfer.sha(checkpoint/"best.pt")
        assert (checkpoint/"training_summary.json").is_file()
        margin,_=core.worker.evaluate.calibrated_margin(raw,unit,prefix,labels[:100],cfg,checkpoint)
        assert core.transfer.sha(checkpoint/"best.pt")==digest
        replay,_=Continuation(cache).query(margin)
        rows=eligible[np.r_[prefix,replay]];y=np.load(ann[case][0])[rows]
        print("Fresh refit ranks differing from physical archive",refit_differences,"same membership; archival head",digest,flush=True)
    np.testing.assert_array_equal(rows,expected);np.testing.assert_array_equal(y,labels)
    (root/"verified.sha256").write_text(core.transfer.sha(file)+"\n")
    print(bank,"replayed two ordered U-Herding batches and all 200 observed labels",flush=True)


def acquire(bank,c,context):
    assert (BASE/"full_replay"/bank/"verified.sha256").exists()
    local,rows,y=run(bank,c,core.ROOT/bank,context[3],1400)
    core.save(core.path(bank,c,"uherding"),local=local,rows=rows,known=y)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");replay(p.parse_args().bank)
