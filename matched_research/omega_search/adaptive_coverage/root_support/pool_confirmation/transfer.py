"""Reuse verified 40k vote orders and fill only the missing native membership cells."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import native_pool as core


ROOT=Path(__file__).resolve().parent
PC=core.P/"cifar100_native_40k_pc_20261203"
VOTES=("sqrt_vote_discount_support","vote_discount_support")
CASES=("cifar100n","clean","sym50","asym50")
PAPER="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
ORDERS={20261207:"7c9bc11fd8bffb519d68c6a3dba34340e2eedbee30869f6e6d751aa98baf6960",
        20261208:"616b6ef3fe3473fca68f3635f74a5865eece4566acebbc0d480ebd40ad157cfa"}
SOURCE="32c06b068a661ab55734683589de0335e1af907a8a970195be0ed16bae3b562f"
ENGINE=core.history


def write(path,rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def paper_order(seed,eligible):
    directory=PC/str(seed)
    meta=core.worker.source.read(directory/"paper_order.json")
    with np.load(directory/"order.npz") as h:
        local,rows=h["local"],h["rows"]
    np.testing.assert_array_equal(eligible[local],rows)
    if (len(np.unique(rows))!=2000 or rows.shape!=(2000,) or not meta["empty_start"] or meta["selector_sha256"]!=PAPER
            or hashlib.sha256(eligible.tobytes()).hexdigest()!=meta["pool_rows_sha256"]
            or hashlib.sha256(rows.tobytes()).hexdigest()!=ORDERS[seed] or meta["ordered_global_rows_sha256"]!=ORDERS[seed]):
        raise ValueError("Changed released ProbCover order or eligible rows")
    return rows


def history(seed,c,m,plan):
    if m in VOTES:
        return ENGINE(seed,c,m,plan)
    if (m,c)!=("probcover","asym50"):
        raise ValueError("Only two missing PC-asymmetric-50 trajectories may receive fits")
    eligible=np.load(ROOT/str(seed)/"inputs/eligible.npy")
    rows=paper_order(seed,eligible)
    noise=plan["noises"][c]
    labels=core.worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
    with (ROOT/str(seed)/"pc_asym50_nn.csv").open() as f:
        nn={int(r["budget"]):r for r in csv.DictReader(f)}
    if sorted(nn)!=list(core.BUDGETS):
        raise ValueError("Missing PC reference checkpoint")
    for b,r in nn.items():
        if r["annotation_sha256"]!=noise["observed_sha256"] or r["membership_key"]!=core.worker.study.membership_key(rows[:b],labels[:b]):
            raise ValueError("Mismatched PC observations")
    return eligible,rows,labels,nn


def prepare():
    core.prepare()
    # core.prepare creates a Cartesian task list. For this supplemental study
    # retain just the 18 required trajectories, including only the two missing PCs.
    for seed,_ in core.POOLS:
        root=ROOT/str(seed)
        plan=core.worker.checked_plan(root)
        plan["tasks"]=[t for t in plan["tasks"] if (seed,t["condition"],t["method"]) in core.TASKS]
        plan["requested_evaluations"]=len(plan["tasks"])*len(core.BUDGETS)
        core.worker.write(root/"plan.json",plan)
        eligible=np.load(root/"inputs/eligible.npy")
        paper_order(seed,eligible)
        for c in CASES:
            for m in VOTES:
                ENGINE(seed,c,m,plan)


def secondaries():
    out=[]
    for seed,_ in core.POOLS:
        root=ROOT/str(seed)
        plan=core.worker.checked_plan(root)
        arrays,eligible,_=core.worker.load_data(root,plan)
        truth=np.load(core.worker.source.read(root/"inputs/provenance.json")["files"]["test.labels"])
        test=core.worker.a.unit_features(arrays["test.features"])
        rows=paper_order(seed,eligible)
        obs=plan["noises"]["asym50"]
        y=core.worker.AcquiredOracle(obs["observed_path"],eligible,obs["observed_sha256"]).query(rows)
        features=core.worker.a.unit_features(arrays["train.features"][rows])
        pc=[]
        for b in core.BUDGETS:
            pred,_=core.worker.evaluate.one_nn(features[:b],y[:b],test,device="cpu")
            pc.append(dict(pool_seed=seed,condition="asym50",method="probcover",budget=b,noise_draw=obs["draw"],
                           annotation_sha256=obs["observed_sha256"],membership_key=core.worker.study.membership_key(rows[:b],y[:b]),
                           one_nn=100*np.mean(pred==truth)))
        write(root/"pc_asym50_nn.csv",pc)
        out.extend(pc)
        for c in CASES:
            for m in VOTES:
                _,rows,labels,saved=ENGINE(seed,c,m,plan)
                train=core.worker.a.unit_features(arrays["train.features"][rows])
                for b in core.BUDGETS:
                    pred,_=core.worker.evaluate.one_nn(train[:b],labels[:b],test,device="cpu")
                    score=100*np.mean(pred==truth)
                    np.testing.assert_allclose(score,float(saved[b]["one_nn"]),rtol=0,atol=.02000001)
                    out.append(dict(saved[b],one_nn=score))
    if len(out)!=90:
        raise ValueError("Expected 80 vote and 10 missing PC readouts")
    write(ROOT/"one_nn.csv",out)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode",choices=("prepare","secondary","audit","fit","collect"))
    args.add_argument("index",type=int,nargs="?")
    a=args.parse_args()
    if core.hash_file(Path(core.__file__))!=SOURCE:
        raise ValueError("Changed frozen 40k native runner")
    core.ROOT=ROOT
    core.CASES=CASES
    core.METHODS=(*VOTES,"probcover")
    core.TASKS=[(seed,c,m) for m in VOTES for c in CASES for seed,_ in core.POOLS]
    core.TASKS.extend((seed,"asym50","probcover") for seed,_ in core.POOLS)
    core.history=history
    if a.mode=="prepare": prepare()
    elif a.mode=="secondary": secondaries()
    elif a.mode=="audit": core.audit("main")
    elif a.mode=="fit": core.fit(a.index)
    else:
        core.collect()
        with (ROOT/"accuracy.csv").open() as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=90 or len({(r["pool_seed"],r["method"],r["condition"],r["budget"]) for r in rows})!=90:
            raise ValueError("Expected all 90 verified native cells")
