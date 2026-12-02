"""Fit the pinned all-label native classifier to fixed, audited ProbCover histories."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from deep_al.vast_noisy.herding20261119 import worker
from snapshot_io import use_copied_inputs

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
GRID = PROJECTS / "cifar100_grid_fill_20261201"
HEADS = PROJECTS / "cifar100_probcover_heads_20261202"
ACQUIRE = PROJECTS / "cifar100_probcover_all_20261202"
CONDITIONS = ("clean","cifar100n","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50")
METHODS = ("probcover","additive_probcover")


def verify_inputs():
    plan = worker.checked_plan(GRID)
    source = worker.source.read(GRID/"inputs/provenance.json")
    human = PROJECTS/"cifar100n_expansion_20261129/inputs"
    clean = Path(source["files"]["train.labels"])
    if worker.a.manifests.file_hash(clean) != source["sha256"]["train.labels"]:
        raise ValueError("Changed native feature bank labels")
    np.testing.assert_array_equal(np.load(clean),np.load(human/"clean.npy"))
    if worker.a.manifests.file_hash(human/"human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Changed official human annotations")
    if plan["budgets"] != list(range(100,2001,100)) or plan["epochs"] != 300 or plan["seed"] != 0:
        raise ValueError("Changed native training design")
    return plan


def prepare():
    plan=verify_inputs()
    plan["tasks"] = [dict(id=f"{c}_{m}",condition=c,method=m,noise_type=plan["noises"][c]["type"],
                          noise_rate=plan["noises"][c]["requested_rate"]) for c in CONDITIONS for m in METHODS]
    plan.update(methods=list(METHODS),requested_evaluations=len(plan["tasks"])*len(plan["budgets"]))
    if not (HEADS/"inputs").exists():
        (HEADS/"inputs").symlink_to(GRID/"inputs",target_is_directory=True)
    worker.write(HEADS/"plan.json",plan)


def history(condition, method, plan, eligible):
    acquired=ACQUIRE/"runs"/condition/method
    with np.load(acquired/"history.npz") as h:
        rows, labels, local = [h[k].copy() for k in ("global_rows","observed_labels","local_indices")]
    if len(rows)!=2000 or len(np.unique(rows))!=len(rows) or np.any(local<0) or local.max()>=len(eligible):
        raise ValueError("Incomplete or invalid purchases")
    np.testing.assert_array_equal(rows,eligible[local])
    noise=plan["noises"][condition]
    oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    np.testing.assert_array_equal(labels,oracle.query(rows))
    with (acquired/"metrics.csv").open() as f:
        records=list(csv.DictReader(f))
    if [int(r["budget"]) for r in records] != plan["budgets"]:
        raise ValueError("Incomplete 1NN trajectory")
    for b,r in zip(plan["budgets"],records):
        if (r["condition"]!=condition or r["method"]!=method or int(r["test_count"])!=10000 or int(r["seed"])!=0
                or r["annotation_sha256"]!=noise["observed_sha256"] or r["membership_key"]!=worker.study.membership_key(rows[:b],labels[:b])):
            raise ValueError(f"Mismatched acquisition provenance at {condition}/{method}/{b}")
    return rows,labels,records


def run(condition, method):
    use_copied_inputs(worker.evaluate.inputs)
    verify_inputs()
    plan=worker.checked_plan(HEADS)
    task=next(t for t in plan["tasks"] if (t["method"],t["condition"])==(method,condition))
    arrays,eligible,_=worker.load_data(HEADS,plan)
    rows,labels,records=history(condition,method,plan,eligible)
    folder=HEADS/"trajectories"/task["id"]
    folder.mkdir(parents=True,exist_ok=True)
    prior=worker.source.read(HEADS/"inputs/prior_fits.json")
    for b,r in zip(plan["budgets"],records):
        selected=rows[:b]
        observed=labels[:b]
        remaining=eligible[~np.isin(eligible,selected)]
        # Both arms use the same first 100; serialize that identical model fit.
        key=r["membership_key"]
        with worker.lock(HEADS/"history_locks"/f"{key}.lock"):
            result=worker.evaluate.checkpoint(HEADS,folder/f"budget_{b:04d}",plan,task,arrays,selected,observed,remaining,prior)
        if abs(result["accuracy_1nn_percent"]-float(r["one_nn"])) > .021 or result["membership_key"]!=key:
            raise ValueError("Native evaluator disagrees with the recorded history")
        print(condition,method,b,result["classifier_accuracy_percent"],result["accuracy_1nn_percent"],flush=True)
    worker.write(folder/"trajectory.json",dict(task,annotation_budget=len(rows),source=str(ACQUIRE/"runs"/condition/method),
                                              history_sha256=hashlib.sha256((ACQUIRE/"runs"/condition/method/"history.npz").read_bytes()).hexdigest()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition",choices=("prepare",*CONDITIONS))
    parser.add_argument("method",choices=METHODS,nargs="?")
    args=parser.parse_args()
    if args.condition=="prepare":
        prepare()
    else:
        run(args.condition,args.method)
