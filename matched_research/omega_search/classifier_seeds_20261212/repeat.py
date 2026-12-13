"""Fit only the original 300-epoch evaluator, holding each selected set fixed."""
import csv
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent
BASE=LIB/"graph_variance_weight_20261211"
sys.path.insert(0,str(BASE))
import evaluate as original
# The acquisition study and native selector share the same Python basename.
sys.path.remove(str(BASE))
from native import worker
import grid
from deep_al.vast_noisy.submission20261019 import membership, training

CASES=[("byol","clean"),("simclr","clean"),("imagenet50","clean"),
       ("byol","cifar100n"),("simclr","cifar100n")]
FOLDER={"regret_pc":"prototype_regret_20261212","joint_pc":"coverage_margin_20261212",
        "cross_pc":"co_coverage_20261212","released_chance":"coverage_margin_20261212",
        "paired_margin":"coverage_margin_20261212","chance_margin":"chance_margin_20261212",
        "uherding_replay":"chance_margin_20261212"}
PRIMARY={"byol":["probcover","regret_pc"],"simclr":["probcover","joint_pc"],
         "imagenet50":["paired_margin","released_chance","uherding_replay","chance_margin"]}
SCREEN=(100,400,800,1400)


def read(bank,case,method,eligible,observed,pin):
    if method=="probcover":
        ids,rows=original.geometry_order(bank,method,eligible)
        table=BASE/"archive_native.csv"
    else:
        loc=LIB/FOLDER[method]/bank
        table=loc/"native"/f"{case}_{method}.csv"
        with np.load(loc/"evaluation/orders"/case/f"{method}.npz") as orders:
            ids=orders["local"]
            rows=orders["rows"]
            np.testing.assert_array_equal(orders["known"],observed[ids])
    assert len(set(ids))==len(ids)==1400 and ids.min()>=0 and ids.max()<len(eligible)
    np.testing.assert_array_equal(eligible[ids],rows)
    with table.open() as f:
        values={int(r["budget"]):r for r in csv.DictReader(f) if r["bank"]==bank and r["method"]==method and
                r["condition"]==case and r["annotation_sha256"]==pin and r["seed"]=="0"}
    y=observed[ids]
    assert set(SCREEN)<=values.keys()
    for b,v in values.items():
        if b<=1400:
            assert v["membership_key"]==original.membership(rows[:b],y[:b])
    return rows,y,values


class Replay:
    def __init__(self,bank,case):
        self.bank,self.case=bank,case
        _,src,view,self.eligible,ann,observed,self.truth=original.t.archive(bank)
        self.obs,self.pin=observed[case],ann[case][1]
        self.base=ROOT/bank/case
        self.base.mkdir(parents=True,exist_ok=True)
        if bank=="imagenet50":
            self.cfg=grid.config()
            self.raw,self.test=grid.features("train"),grid.features("test")
            self.val=np.load(src/"inputs/validation.npy")
            self.val_y=np.load(grid.BANK/"train_targets.npy")[self.val]
            np.testing.assert_array_equal(np.load(grid.BANK/"test_targets.npy"),self.truth)
        else:
            arrays,eligible,self.cfg=worker.load_data(src,worker.checked_plan(src))
            np.testing.assert_array_equal(self.eligible,eligible)
            self.raw,self.test=arrays["train.features"],arrays["test.features"]
            self.val=np.load(src/"inputs/partitions/validation_indices.npy")
            self.val_y=np.load(src/"inputs/validation_labels.npy")
        assert not np.intersect1d(self.val,self.eligible).size
        assert self.cfg.RNG_SEED==0 and self.cfg.OPTIM.MAX_EPOCH==300
        self.c=self.cfg.MODEL.NUM_CLASSES
        assert self.c==(50 if bank=="imagenet50" else 100)
        self.unit_test=worker.a.unit_features(self.test)
        assert self.truth.size==len(self.test)
        self.memory={}

    def predict(self,rows,y,seed):
        k=original.membership(rows,y)
        if (k,seed) in self.memory:return self.memory[k,seed]
        out=self.base/f"pred_{seed}_{k}.npy"
        if out.exists():
            pred=np.load(out,allow_pickle=False)
        else:
            cfg=self.cfg.clone()
            cfg.defrost()
            cfg.RNG_SEED=seed
            x=self.raw
            labeled=rows
            validation=self.val
            if self.bank=="imagenet50":
                x=np.concatenate([x[rows],x[self.val]])
                labeled=np.arange(len(rows))
                validation=np.arange(len(rows),len(x))
            q=np.full((len(x),self.c),1./self.c,dtype=np.float32)
            confidence=np.ones(len(x),dtype=np.float32)
            group=membership.make(q,confidence,np.zeros(len(x),bool),labeled,y,validation,"observed_ce")
            np.testing.assert_array_equal(group["indices"],labeled)
            np.testing.assert_array_equal(group["labels"][labeled],y)
            assert group["hard"].sum()==len(labeled) and not group["soft"].any()
            with tempfile.TemporaryDirectory() as d:
                model,_=training.fit(x,self.c,group,q,confidence,validation,self.val_y,self.test,cfg,
                                     Path(d)/"fit",device="cuda")
                if self.bank=="imagenet50":
                    pred=worker.evaluate.logits(model,self.unit_test).argmax(axis=1)
                else:
                    pred=worker.a.predict(model,self.unit_test,"cuda",batch_size=cfg.TRAIN.BATCH_SIZE)
                    np.testing.assert_array_equal(pred,training.predict_checkpoint(Path(d)/"fit/best.pt",self.test,"cuda"))
            tmp=out.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:np.save(f,pred)
            tmp.replace(out)
        assert pred.shape==self.truth.shape and pred.min()>=0 and pred.max()<self.c
        self.memory[k,seed]=pred
        return pred

    def run(self,stage):
        methods=PRIMARY[self.bank]
        if stage=="cross":
            assert self.bank!="imagenet50"
            methods=["probcover","cross_pc"]
        orders={a:read(self.bank,self.case,a,self.eligible,self.obs,self.pin) for a in methods}
        receipt=[]
        def measure(method,b,seed):
            rows,y,cert=orders[method]
            pred=self.predict(rows[:b],y[:b],seed)
            score=float(100*np.mean(pred==self.truth))
            result=dict(bank=self.bank,condition=self.case,method=method,budget=b,eval_seed=seed,
                acquisition_seed=0,annotation_sha256=self.pin,membership_key=cert[b]["membership_key"],
                test_count=len(pred),mlp=score,archive_seed_zero=float(cert[b]["mlp"]),
                prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest())
            receipt.append(result)
            original.write_csv(self.base/(stage+".csv"),receipt)
            print(method,b,seed,score,"seed zero",cert[b]["mlp"],flush=True)
            if seed==0:np.testing.assert_allclose(score,float(cert[b]["mlp"]),atol=1e-5,rtol=0)
        for b in (100,400):
            for method in methods:measure(method,b,0)
        for seed in (1,2):
            for b in SCREEN:
                for method in methods:measure(method,b,seed)


if __name__=="__main__":
    Replay(*CASES[int(sys.argv[1])]).run(sys.argv[2])
