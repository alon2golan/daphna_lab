"""Use the released U-Herding selector on clean ImageNet50; assess frozen galleries on both splits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import grid

P=Path("/cs/labs/daphna/tomn/projects")
ROOT=Path(__file__).resolve().parent
SRC=P/"imagenet50_covsplit_20261208"
ARCH=P/"cifar100_published_uherding_byol_20261203"
CON=P/"covherding_consensus_target_20261211/imagenet50"
BAL=P/"covherding_balanced_coverage_20261211/imagenet50"
BUDGETS=tuple(range(100,1401,100))
ARM="released_uherding"
PRIMARY=("maxherding","uherding","probcover","pc_calibrated")


def sha(path):
    return grid.digest(path)


def adapter():
    # Only change the external dataset name in the pinned lab binding. The
    # released classifier-independent source and candidate-count code remain byte-identical.
    path=ARCH/"run.py"
    assert sha(path)=="11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"
    txt=path.read_text()
    assert txt.count('"CIFAR100"')==2
    ns=dict(__name__="imagenet50_release_binding",__file__=str(path))
    exec(compile(txt.replace('"CIFAR100"','"IMAGENET50"'),str(path),"exec"),ns)
    ns["verified_source"]()
    return ns


def pool():
    inputs=SRC/"inputs"
    assert sha(inputs/"eligible.npy")=="1177350899915a39aeb691ff6b823873f9dcd4ed9bfeaae149427eb245570f3e"
    assert sha(inputs/"validation.npy")=="0e6ef6df9cd7c9f1c61f7cc8c0c3364bffa4638d33f5b40d068f7dfba62293aa"
    eligible=np.load(inputs/"eligible.npy")
    val=np.load(inputs/"validation.npy")
    assert (len(eligible),len(val))==(57847,6427)
    np.testing.assert_array_equal(np.sort(np.r_[eligible,val]),np.arange(64274))
    return inputs,eligible,val


def acquire():
    inputs,eligible,_=pool()
    proof=json.loads((inputs/"bank_hashes.json").read_text())
    chk="0f84d22ef9392ca8bd1f1a85d2c08e2ec28d43352699912861fa9379016f0f36"
    assert sha(inputs/"bank/train_features.npy")==proof["train_features.npy"]=="a1721271472ba9b2731bf2261a2f10f4e6ee6ad089adc34402317bbac0c642ab"
    assert sha(inputs/"bank/train_targets.npy")==sha(inputs/"clean.npy")==chk
    cfg=grid.config()
    assert (cfg.RNG_SEED,cfg.MODEL.NUM_CLASSES,cfg.MODEL.FEATURE_DIM,cfg.OPTIM.MAX_EPOCH)==(0,50,2048,300)
    raw=np.asarray(grid.features("train")[eligible])
    normalized=grid.worker.a.unit_features(raw)
    dataset=torch.utils.data.TensorDataset(torch.from_numpy(normalized),torch.zeros(len(eligible),dtype=torch.long))
    lib=adapter()
    selector,count=lib["released_selector"](raw)
    oracle=grid.worker.AcquiredOracle(inputs/"clean.npy",eligible,chk)
    rng=np.random.RandomState(0)
    proof_rng=np.random.RandomState(0)
    selected=np.array([],dtype=np.int64)
    answers=np.array([],dtype=np.int64)
    remaining=np.arange(len(eligible))
    audit=[]
    for b in BUDGETS:
        folder=ROOT/"rounds"/f"{b:04d}"
        folder.mkdir(exist_ok=True,parents=True)
        target=folder/"history.npz"
        expected=proof_rng.permutation(remaining)[:count(len(selected),100,35000)]
        if target.is_file():
            with np.load(target) as d:
                np.testing.assert_array_equal(d["previous"],selected)
                batch,candidate,delta,temp=d["picked"],d["candidate"],float(d["bandwidth"]),float(d["temperature"])
                saved=d["answers"]
            np.testing.assert_array_equal(rng.permutation(remaining)[:len(candidate)],candidate)
        else:
            batch,candidate,delta,temp=lib["choose"](selector,count,rng,raw,normalized,dataset,cfg,selected,answers,remaining,folder)
            saved=None
        np.testing.assert_array_equal(candidate,expected)
        assert len(batch)==len(np.unique(batch))==100 and np.isin(batch,candidate).all()
        assert not np.isin(batch,selected).any() and delta>0 and temp>0
        y=oracle.query(eligible[batch])
        if saved is not None:
            np.testing.assert_array_equal(saved,y)
        else:
            grid.worker.study.save_npz(target,previous=selected,picked=batch,candidate=candidate,answers=y,bandwidth=delta,temperature=temp)
        selected=np.r_[selected,batch]
        answers=np.r_[answers,y]
        remaining=np.setdiff1d(remaining,batch)
        audit.append(dict(budget=b,candidate_count=len(candidate),bandwidth=delta,temperature=temp,
                          membership_key=grid.worker.study.membership_key(eligible[selected],answers),history_sha256=sha(target)))
        grid.worker.write(ROOT/"acquisition.json",audit)
        torch.cuda.empty_cache()
        print("Authenticated released selector",b,len(candidate),delta,flush=True)
    grid.worker.study.save_npz(ROOT/"order.npz",local=selected,rows=eligible[selected],known=answers)


def score():
    from exploratory_nn import neighbors,load_order
    inputs,eligible,val=pool()
    bank=inputs/"bank"
    for name,pin in json.loads((inputs/"bank_hashes.json").read_text()).items():
        assert sha(bank/name)==pin
    x=np.load(bank/"train_features.npy",mmap_mode="r")
    y=np.load(bank/"train_targets.npy")
    proof=json.loads((CON/"validation_audit.json").read_text())
    paths={ARM:ROOT/"order.npz","consensus_target":CON/"orders/consensus_target.npz",
           "pc_calibrated":BAL/"orders/pc_calibrated.npz",
           **{m:SRC/"orders/clean"/(m+".npz") for m in ("maxherding","uherding","probcover")}}
    orders={}
    for m,f in paths.items():
        if m!=ARM:
            assert sha(f)==proof["order_sha256"][m]
        orders[m]=load_order(f,eligible)
        assert not np.intersect1d(orders[m],val).size
    np.testing.assert_array_equal(orders["probcover"],orders["pc_calibrated"])
    with np.load(paths[ARM]) as f:
        np.testing.assert_array_equal(f["known"],y[orders[ARM]])
    out=[];summary=[]
    for split,z,truth in (("official_test",np.load(bank/"test_features.npy",mmap_mode="r"),np.load(bank/"test_targets.npy")),
                          ("heldout_train",x[val],y[val])):
        assert len(truth)==(2500 if split=="official_test" else 6427)
        correct={m:(y[neighbors(x,z,o)]==truth) for m,o in orders.items()}
        accuracy={m:v.mean(axis=1)*100 for m,v in correct.items()}
        for ref in (*PRIMARY,ARM,"best_prior_four","best_prior_four_plus_released_u"):
            methods=(PRIMARY if ref=="best_prior_four" else (*PRIMARY,ARM) if ref=="best_prior_four_plus_released_u" else (ref,))
            best=np.maximum.reduce([accuracy[m] for m in methods])
            delta=accuracy["consensus_target"]-best
            summary.append(dict(split=split,n=len(truth),reference=ref,budgets=14,wins=int((delta>1e-8).sum()),
                                ties=int((np.abs(delta)<=1e-8).sum()),mean_gain_pp=float(delta.mean())))
            for i,b in enumerate(BUDGETS):
                out.append(dict(split=split,budget=b,n=len(truth),reference=ref,strongest=max(methods,key=lambda m:accuracy[m][i]),
                                consensus_1nn=accuracy["consensus_target"][i],reference_1nn=best[i],delta_pp=delta[i]))
    grid.base.write(ROOT/"paired.csv",out)
    grid.base.write(ROOT/"summary.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("acquire","score"))
    globals()[cli.parse_args().action]()
