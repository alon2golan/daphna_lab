"""Conditional paired test-image intervals for a promoted acquisition vs its original parent."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from evaluate import ROOT, P, BUDGETS, CHECK, t, write_csv

PARENT={"spectral_max":"maxherding","spectral_pc":"probcover"}
sys.path.insert(0,str(P/"prototype_maxherding_20261211/confirmation"))
from intervals import intervals


def paired_interval(own,ref,truth):
    # One copy of each test image contributes every budget and both policies together.
    deltas=100*((own==truth).astype(float)-(ref==truth).astype(float)).mean(axis=0)
    mean,bounds=intervals(deltas[:,None],truth)
    return float(mean[0]),float(bounds[0,0]),float(bounds[1,0])


def find_native(bank,case,method,b,key):
    folder=ROOT/bank/"evaluation"
    if bank=="imagenet50":
        path=folder/"scores"/(key+".predictions.npy")
        return np.load(path) if path.is_file() else None
    sources=[folder,P/"cifar100_covsplit_20261208"/bank]
    if bank=="byol":
        sources += [P/"cifar100_herding_20261119/study",P/"cifar100_grid_fill_20261201",
            P/"cifar100n_expansion_20261129/herding/reference",P/"cifar100_probcover_all_20261202"]
    for source in sources:
        for rel in [Path("trajectories")/f"{case}_{method}",Path("runs")/case/method]:
            path=source/rel/f"budget_{b:04d}/metrics.json"
            if not path.is_file():continue
            metric=t.read(path)
            if metric.get("membership_key")!=key:continue
            fit=Path(metric["classifier_checkpoint"]).parent
            result=t.read(fit/"result.json");file=fit/"test_predictions.npy"
            if t.sha(file)!=result["test_predictions_sha256"]:raise ValueError("Prediction hash mismatch")
            return np.load(file)
    return None


def run(bank,arm,case):
    meta=t.read(ROOT/bank/"evaluation_manifest.json")
    _,_,view,_,_,_,truth=t.archive(bank)
    assert t.sha(view/"test_targets.npy")==meta["test_targets_sha256"]
    reference=PARENT[arm]
    with (ROOT/"accuracy.csv").open() as f:
        table={(r["method"],int(r["budget"])):r for r in csv.DictReader(f)
               if r["bank"]==bank and r["condition"]==case and r["annotation_sha256"]==meta["annotations"][case][1]}
    results=[]
    for metric in ["one_nn","mlp"]:
        wanted=[b for b in BUDGETS if all((m,b) in table and table[m,b][metric]!="" for m in (arm,reference))]
        if not wanted:continue
        predictions=[]
        for m in (arm,reference):
            values=[]
            if metric=="one_nn":
                path=ROOT/bank/"evaluation/one_nn_predictions"/case/(m+".npz")
                with np.load(path) as f:
                    ix={int(v):i for i,v in enumerate(f["budgets"])};values=[f["predictions"][ix[b]] for b in wanted]
            else:
                values=[find_native(bank,case,m,b,table[m,b]["membership_key"]) for b in wanted]
            predictions.append(values)
        if any(v is None for values in predictions for v in values):
            results.append(dict(bank=bank,candidate=arm,reference=reference,condition=case,metric=metric,
                budgets=len(wanted),status="original_prediction_missing",mean_pp="",lo95_pp="",hi95_pp="",test_count=len(truth)))
            continue
        for m,values in zip((arm,reference),predictions):
            for v,b in zip(values,wanted):
                assert v.shape==truth.shape
                # Tied float32 nearest-neighbor values may differ across devices. An interval
                # must describe precisely the scored readout; never silently substitute predictions.
                observed=float(table[m,b][metric])
                if abs(100*np.mean(v==truth)-observed)>1e-5:
                    raise ValueError(f"{bank} {case} {m} {b} {metric}: archive prediction/score mismatch")
        mean,lo,hi=paired_interval(np.stack(predictions[0]),np.stack(predictions[1]),truth)
        results.append(dict(bank=bank,candidate=arm,reference=reference,condition=case,metric=metric,
            budgets=len(wanted),status="verified",mean_pp=mean,lo95_pp=lo,hi95_pp=hi,test_count=len(truth)))
    dest=ROOT/bank/"intervals";dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/f"{case}_{arm}.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("arm",choices=PARENT);p.add_argument("case")
    a=p.parse_args();run(a.bank,a.arm,a.case)
