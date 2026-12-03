"""Evaluate the authors' unmodified U-Herding selector with BYOL and a matched native head."""
import argparse
import csv
import importlib.util
import pickle
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch

from deep_al.vast_noisy.herding20261119 import worker
from snapshot_io import use_copied_inputs

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P/"cifar100_published_uherding_byol_20261203"
GRID = P/"cifar100_grid_fill_20261201"
HUMAN = P/"cifar100n_expansion_20261129/inputs"
METHOD = "released_uherding_byol"
CONDITIONS = ("cifar100n","clean","sym20","asym20","sym30","asym30","sym40","asym40","sym50","asym50")
PINNED = {
    "uherding.py": "ea6bdb585893bea7f88b79a87af8a8a066145a82156cb8a6fa62dec1bdb03d0c",
    "io.py": "c10a2c4a1bc96f2c14481af6c38c4b868f7009e80525f7a30919167ee78636b1",
    "LICENSE": "e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd",
}


def verified_source():
    for name,expected in PINNED.items():
        if worker.a.manifests.file_hash(ROOT/"authors"/name)!=expected:
            raise ValueError(f"Changed released U-Herding dependency: {name}")


def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def released_selector(features):
    verified_source()
    io=import_file("published_uh_io",ROOT/"authors/io.py")
    def load_features(name,seed,*,train,is_diffusion,feature_type,dataset):
        if name!="CIFAR100" or seed!=0 or not train or is_diffusion or feature_type!="byol" or len(dataset)!=len(features):
            raise ValueError("Unexpected request for released BYOL features")
        return features
    # The authors' source is imported byte-for-byte. Bind its two pycls
    # dependencies during import, retaining the original candidate-size function.
    package=ModuleType("pycls")
    datasets=ModuleType("pycls.datasets")
    ds_utils=ModuleType("pycls.datasets.utils")
    utils=ModuleType("pycls.utils")
    ds_utils.load_features=load_features
    package.datasets,datasets.utils,package.utils,utils.io=datasets,ds_utils,utils,io
    with patch.dict(sys.modules,{"pycls":package,"pycls.datasets":datasets,"pycls.datasets.utils":ds_utils,
                                "pycls.utils":utils,"pycls.utils.io":io}):
        release=import_file("published_uh_selector",ROOT/"authors/uherding.py")
    return release.UHerding,io.compute_cand_size


class Settings(dict):
    __getattr__=dict.__getitem__


class Inference(torch.nn.Module):
    def __init__(self,head=None):
        super().__init__()
        self.head=head

    def forward(self,x,unused_label):
        if self.head is None:
            raise RuntimeError("The published cold start should not request logits")
        return {"preds":self.head(x)}


class Pool:
    def getSequentialDataLoader(self,indexes,batch_size,data):
        sequence=torch.utils.data.Subset(data,np.asarray(indexes,dtype=np.int64))
        return torch.utils.data.DataLoader(sequence,batch_size=batch_size,shuffle=False,num_workers=0)


def prepare():
    verified_source()
    plan=worker.checked_plan(GRID)
    inputs=GRID/"inputs"
    source=worker.source.read(inputs/"provenance.json")
    clean=Path(source["files"]["train.labels"])
    if worker.a.manifests.file_hash(clean)!=source["sha256"]["train.labels"]:
        raise ValueError("Native clean-label bank changed")
    np.testing.assert_array_equal(np.load(clean),np.load(HUMAN/"clean.npy"))
    expected="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
    if worker.a.manifests.file_hash(HUMAN/"human.npy")!=expected or plan["noises"]["cifar100n"]["observed_sha256"]!=expected:
        raise ValueError("Unexpected human annotations")
    if (plan["epochs"],plan["seed"],plan["eligible_count"],plan["test_count"],plan["validation_count"])!=(300,0,45000,10000,5000):
        raise ValueError("Unexpected evaluation design")
    if set(CONDITIONS)!=set(plan["noises"]) or plan["budgets"]!=list(range(100,2001,100)):
        raise ValueError("Unexpected budgets or noise conditions")
    if not (ROOT/"inputs").exists():
        (ROOT/"inputs").symlink_to(inputs,target_is_directory=True)
    plan.update(methods=[METHOD],tasks=[dict(id=f"{c}_{METHOD}",method=METHOD,condition=c,noise_type=plan["noises"][c]["type"],
                                             noise_rate=plan["noises"][c]["requested_rate"]) for c in CONDITIONS],
                requested_evaluations=len(CONDITIONS)*len(plan["budgets"]))
    worker.write(ROOT/"plan.json",plan)


def choose(cls,expected_count,rng,features,normalized,dataset,cfg,local,labels,remaining,query_dir):
    temp=1.
    model=Inference()
    native_margin=None
    if len(local):
        folder=query_dir/"probe"
        native_margin,meta=worker.evaluate.calibrated_margin(features,normalized,local,labels,cfg,folder)
        temp=float(meta["temperature"])
        checkpoint=torch.load(folder/"best.pt",weights_only=True,map_location="cpu")
        head=worker.a.model.MLPClassifierTorch(features.shape[1],256,cfg.MODEL.NUM_CLASSES)
        head.load_state_dict(checkpoint["state_dict"])
        model=Inference(head)
    release_cfg=Settings(DATASET=Settings(NAME="CIFAR100"),RNG_SEED=0,
                         ACTIVE_LEARNING=Settings(UNC_TRANS_FN="identity",SAMPLING_FN="uherding_margin",NORMALIZE=False,
                                                  ADAPTIVE_DELTA=True,UNC_FEATURE="byol",FEATURE="byol",TEMP=temp),
                         TRAIN=Settings(BATCH_SIZE=cfg.TRAIN.BATCH_SIZE),NUM_GPUS=1,EXP_DIR=str(query_dir))
    for key in ("COVERAGE","UNCERTAINTY","INDICES","LOGIT"):
        release_cfg[key+"_PATH"]=str(query_dir/f"{key.lower()}.pkl")
    # The constructor draws from numpy's global RNG. Isolate the seed-0 candidate
    # sequence from the native evaluation/training helpers that also reset numpy.
    outer=np.random.get_state()
    try:
        np.random.set_state(rng.get_state())
        selector=cls(release_cfg,local,remaining,100,1.,model,dataObj=Pool(),dataset=dataset,
                     kernel="rbf",permute=True)
        rng.set_state(np.random.get_state())
    finally:
        np.random.set_state(outer)
    if len(selector.uSet)!=min(len(remaining),expected_count(len(local),100,35000)):
        raise ValueError("Released candidate sample count changed")
    picked,next_remaining=selector.select_samples()
    if native_margin is not None:
        with (query_dir/"uncertainty.pkl").open("rb") as f:
            estimated=pickle.load(f)[-1]
        np.testing.assert_array_equal(estimated[:len(local)],np.zeros(len(local)))
        np.testing.assert_allclose(estimated[len(local):],native_margin[selector.uSet],rtol=2e-4,atol=1e-5)
    np.testing.assert_array_equal(next_remaining,np.setdiff1d(remaining,picked))
    return picked,selector.uSet,float(selector.delta),temp


def run(index):
    use_copied_inputs(worker.evaluate.inputs)
    plan=worker.checked_plan(ROOT)
    task=plan["tasks"][index]
    arrays,eligible,cfg=worker.load_data(ROOT,plan)
    features=np.asarray(arrays["train.features"][eligible])
    normalized=worker.a.unit_features(features)
    # No pool labels are supplied to the released dataloader. The lab MLP
    # consumes only a unit BYOL vector; zero is the unused API placeholder.
    dataset=torch.utils.data.TensorDataset(torch.from_numpy(normalized),torch.zeros(len(eligible),dtype=torch.long))
    cls,cand_size=released_selector(features)
    noise=plan["noises"][task["condition"]]
    oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    prior=worker.source.read(ROOT/"inputs/prior_fits.json")
    rng=np.random.RandomState(0)
    local=np.empty(0,dtype=np.int64)
    labels=np.empty(0,dtype=np.int64)
    remaining=np.arange(len(eligible))
    folder=ROOT/"trajectories"/task["id"]
    for b in plan["budgets"]:
        query_dir=folder/f"query_{b:04d}"
        query_dir.mkdir(parents=True,exist_ok=True)
        order=query_dir/"history.npz"
        if order.exists():
            with np.load(order) as h:
                np.testing.assert_array_equal(h["previous"],local)
                candidate=rng.permutation(remaining)[:cand_size(len(local),100,35000)]
                np.testing.assert_array_equal(candidate,h["candidate"])
                picked=h["picked"]
                recorded=h["answers"]
            answers=oracle.query(eligible[picked])
            np.testing.assert_array_equal(answers,recorded)
        else:
            if b==100:
                common=ROOT/"released_first_batch.npz"
                with worker.lock(ROOT/"released_first_batch.lock"):
                    if common.exists():
                        with np.load(common) as h:
                            picked,candidate=h["picked"],h["candidate"]
                        np.testing.assert_array_equal(candidate,rng.permutation(remaining)[:cand_size(0,100,35000)])
                        delta,temp=1.,1.
                    else:
                        picked,candidate,delta,temp=choose(cls,cand_size,rng,features,normalized,dataset,cfg,local,labels,remaining,query_dir)
                        worker.study.save_npz(common,picked=picked,candidate=candidate)
            else:
                picked,candidate,delta,temp=choose(cls,cand_size,rng,features,normalized,dataset,cfg,local,labels,remaining,query_dir)
            if len(np.unique(picked))!=100 or not np.isin(picked,candidate).all() or np.isin(picked,local).any():
                raise ValueError("Released acquisition returned an invalid query")
            answers=oracle.query(eligible[picked])
            worker.study.save_npz(order,previous=local,picked=picked,candidate=candidate,answers=answers,bandwidth=delta,temperature=temp)
        local=np.r_[local,picked]
        labels=np.r_[labels,answers]
        remaining=np.setdiff1d(remaining,picked)
        torch.cuda.empty_cache()
        result=worker.evaluate.checkpoint(ROOT,folder/f"budget_{b:04d}",plan,task,arrays,eligible[local],labels,eligible[remaining],prior)
        print(task["id"],b,result["classifier_accuracy_percent"],result["accuracy_1nn_percent"],flush=True)
    worker.write(folder/"complete.json",dict(task,budgets=plan["budgets"],source=PINNED["uherding.py"]))


def collect():
    verified_source()
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/"inputs/eligible.npy")
    first=None
    out=[]
    for task in plan["tasks"]:
        folder=ROOT/"trajectories"/task["id"]
        noise=plan["noises"][task["condition"]]
        oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
        rows=np.empty(0,dtype=np.int64)
        labels=np.empty(0,dtype=np.int64)
        for b in plan["budgets"]:
            metrics=folder/f"budget_{b:04d}/metrics.json"
            if not metrics.exists():
                break
            with np.load(folder/f"query_{b:04d}/history.npz") as h:
                np.testing.assert_array_equal(eligible[h["previous"]],rows)
                picked=eligible[h["picked"]]
                y=oracle.query(picked)
                np.testing.assert_array_equal(y,h["answers"])
                width=float(h["bandwidth"])
                temp=float(h["temperature"])
                count=len(h["candidate"])
            rows=np.r_[rows,picked]
            labels=np.r_[labels,y]
            key=worker.study.membership_key(rows,labels)
            r=worker.source.read(metrics)
            if (len(np.unique(rows)),r["membership_key"],r["id"],r["annotation_budget"],r["full_test_count"])!=(b,key,task["id"],b,10000):
                raise ValueError("Invalid published U-Herding checkpoint")
            if b==100:
                if first is not None:
                    np.testing.assert_array_equal(rows,first)
                first=rows.copy()
            out.append(dict(condition=task["condition"],method=METHOD,budget=b,seed=0,mlp=r["classifier_accuracy_percent"],
                            one_nn=r["accuracy_1nn_percent"],membership_key=key,annotation_sha256=noise["observed_sha256"],
                            bandwidth=width,temperature=temp,unlabeled_candidates=count))
    if out:
        tmp=ROOT/"accuracy.tmp"
        with tmp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        tmp.replace(ROOT/"accuracy.csv")
    print(len(out),"verified released selector checkpoints",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","collect",*map(str,range(10))])
    action=p.parse_args().action
    if action=="prepare":
        prepare()
    elif action=="collect":
        with worker.lock(ROOT/"export.lock"):
            collect()
    else:
        run(int(action))
