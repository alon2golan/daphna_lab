"""Retrospective error difference by a test image's unlabeled neighborhood size."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import density
from density import worker

CONF = density.P/"cifar100_radius_confirmation_20261203"
STOCK = density.P/"cifar100_herding_20261119/study"
ARMS = ("maxherding","sqrt_radius_degree")
BIN_NAMES = ("zero","1-3","4-23","24+")


def count_neighbors(features,train):
    bank=torch.from_numpy(train)
    counts=[]
    for start in range(0,len(features),128):
        x=torch.from_numpy(np.ascontiguousarray(features[start:start+128]))
        counts.append((torch.cdist(x,bank)<.65).sum(1).numpy())
    return np.concatenate(counts)


def make_bins():
    plan=worker.checked_plan(density.ROOT)
    arrays,eligible,_=worker.load_data(density.ROOT,plan)
    train=worker.a.unit_features(arrays["train.features"][eligible])
    test=worker.a.unit_features(arrays["test.features"])
    degree=np.load(density.ROOT/"degree.npy")
    audit=np.random.default_rng(5503).choice(len(train),256,replace=False)
    np.testing.assert_array_equal(count_neighbors(train[audit],train),degree[audit])
    counts=count_neighbors(test,train)
    bins=np.digitize(counts,[1,4,24])
    worker.study.save_npz(density.ROOT/"test_density.npz",counts=counts,bins=bins,test_ids=arrays["test.sample_ids"])
    print("Bin counts",np.bincount(bins),flush=True)


def reference(condition):
    if condition=="cifar100n":
        root=density.HUMAN.parent/"herding/reference"
    elif condition in ("asym40","sym40"):
        root=density.GRID
    else:
        root=STOCK
    return root/"trajectories"/f"{condition}_maxherding"


def save(name, records):
    if records:
        pending=name.with_suffix(".tmp")
        with pending.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        pending.replace(name)


def results(confirmation):
    root=CONF if confirmation else density.ROOT
    plan=worker.checked_plan(density.ROOT)
    prov=worker.source.read(density.ROOT/"inputs/provenance.json")
    eligible=np.load(density.ROOT/"inputs/eligible.npy")
    clean=np.load(prov["files"]["train.labels"])
    np.testing.assert_array_equal(clean,np.load(density.HUMAN/"clean.npy"))
    if worker.a.manifests.file_hash(prov["files"]["test.labels"]) != prov["sha256"]["test.labels"]:
        raise ValueError("Changed clean test labels")
    truth=np.load(prov["files"]["test.labels"])
    test_ids=np.load(prov["files"]["test.sample_ids"])
    with np.load(density.ROOT/"test_density.npz") as f:
        np.testing.assert_array_equal(f["test_ids"],test_ids)
        bins=f["bins"]
    degree=np.load(density.ROOT/"degree.npy")
    index=np.full(len(clean),-1,dtype=int)
    index[eligible]=np.arange(len(eligible))
    rows_by_arm=dict(sqrt_radius_degree=density.purchases("sqrt_radius_degree"),
                     maxherding=np.load(STOCK/"trajectories/clean_maxherding/selected_indices.npy"))
    scores,purchases=[],[]
    for head in ((101,202) if confirmation else (0,)):
        per_seed=root/str(head) if confirmation else root
        noise_plan=worker.source.read(per_seed/"plan.json") if confirmation else plan
        for c in density.CONDITIONS:
            noise=noise_plan["noises"][c]
            labels=np.load(noise["observed_path"])
            for b in ([400,800,1200,1600,2000] if confirmation else plan["budgets"]):
                if b<400 or 800<b<1200:
                    continue
                phase="400-800" if b<=800 else "1200-2000"
                paths={}
                for arm in ARMS:
                    base=per_seed/"trajectories"/f"{c}_{arm}"
                    if not confirmation and arm=="maxherding":
                        base=reference(c)
                    paths[arm]=base/f"budget_{b:04d}/metrics.json"
                if not all(f.exists() for f in paths.values()):
                    continue
                predictions={}
                for arm,path in paths.items():
                    r=worker.source.read(path)
                    rows=rows_by_arm[arm][:b]
                    if (r["annotation_budget"],r["full_test_count"],r["membership_key"]) != (b,len(test_ids),worker.study.membership_key(rows,labels[rows])):
                        raise ValueError(f"Unexpected fitted history: {path}")
                    cache=Path(r["classifier_checkpoint"]).parent
                    np.testing.assert_array_equal(np.load(cache/"test_sample_ids.npy"),test_ids)
                    mlp=np.load(cache/"test_predictions.npy")
                    with np.load(r["predictions_1nn"]) as nn:
                        np.testing.assert_array_equal(nn["test_sample_ids"],test_ids)
                        knn=nn["predictions"]
                    for k,p,expected in (("mlp",mlp,r["classifier_accuracy_percent"]),("one_nn",knn,r["accuracy_1nn_percent"])):
                        if abs(100*np.mean(p==truth)-expected)>1e-7:
                            raise ValueError(f"Predictions disagree with metric: {path}")
                        predictions[(arm,k)]=p
                    purchases.append(dict(seed=head,condition=c,phase=phase,budget=b,method=arm,
                                          mean_degree=degree[index[rows]].mean(),incorrect_fraction=np.mean(labels[rows]!=clean[rows]),
                                          distinct_clean=np.unique(clean[rows]).size,distinct_observed=np.unique(labels[rows]).size))
                for k in ("mlp","one_nn"):
                    first=predictions[("maxherding",k)]==truth
                    second=predictions[("sqrt_radius_degree",k)]==truth
                    for idx,name in enumerate(BIN_NAMES):
                        w=bins==idx
                        scores.append(dict(seed=head,condition=c,phase=phase,budget=b,metric=k,
                                           density_bin=name,n=int(w.sum()),corrected=int((~first & second & w).sum()),
                                           introduced=int((first & ~second & w).sum()),max_correct=int((first & w).sum()),
                                           sqrt_correct=int((second & w).sum())))
    save(root/"error_profile.csv",scores)
    save(root/"purchased.csv",purchases)
    print("Wrote",len(scores),"stratum records and",len(purchases),"acquisition diagnostics",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("bins","original","confirmation"))
    mode=parser.parse_args().mode
    if mode=="bins":
        make_bins()
    else:
        results(mode=="confirmation")
