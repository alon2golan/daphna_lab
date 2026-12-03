"""Compare current priorities on exactly the same recorded U-Herding purchases."""
import argparse
import csv
from pathlib import Path

import numpy as np

import native
from native import worker
from nearest import write
from selector import Continuation
from snapshot_io import use_copied_inputs
from trend import nearest_purchased_pairs
from weight import radius_graph, target_weights
from weights import mix, trust


ROOT = Path(__file__).resolve().parent
PC = native.PROJECTS/"cifar100_probcover_all_20261202"
CACHE = native.PROJECTS/"cifar100_broadcast_margin_20261129/sparse/cache"
METHODS = ("hard_endpoint","equal_mix","agreement_mix")
BUDGETS = (400,1200,2000)


def reference(c):
    study = native.GRID if c in ("sym40","asym40") else (native.HUMAN.parent/"herding/reference" if c=="cifar100n" else native.STOCK)
    return study/"trajectories"/f"{c}_uherding"


def select(i):
    c=native.CONDITIONS[i]
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/"inputs/eligible.npy")
    matrix=worker.similarity(plan)
    first=np.load(CACHE/"first.npy")
    native_hash=worker.source.read(Path(plan["geometry"])/"geometry.json")["files"]["rbf"]["sha256"]
    if worker.source.read(CACHE/"cache.json")["rbf_sha256"]!=native_hash:
        raise ValueError("Sparse coverage differs from native Gaussian kernel")
    with np.load(PC/"verified.npz") as proof, np.load(PC/"edges.npz") as edges:
        if str(proof["edge_sha"])!=worker.a.manifests.file_hash(PC/"edges.npz"):
            raise ValueError("Changed original neighborhood graph")
        graph=radius_graph(edges["edges"],len(eligible))
    noise=plan["noises"][c]
    for b in BUDGETS:
        hist=reference(c)
        with np.load(hist/f"query_{b//100:02d}.npz") as old:
            bought=old["previous_local_rows"]
            planned=old["local_indices"]
            v=old["weights"]
        np.testing.assert_array_equal(bought[:100],first)
        if len(bought)!=b-100:
            raise ValueError("Wrong U-Herding prefix")
        oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
        observed=oracle.query(eligible[bought])
        _,peer=nearest_purchased_pairs(matrix[np.ix_(bought,bought)])
        r,agreement,chance=trust(observed,peer)
        H,_=target_weights(graph,bought,observed,"uncovered_support")
        for method,f in (("uherding",1.),("hard_endpoint",0.),("equal_mix",.5),("agreement_mix",r)):
            state=Continuation(CACHE)
            for idx in bought[len(first):]:
                state.add(idx)
            omega=v if method=="uherding" else mix(H,v,f)
            new,_=state.query(omega)
            if method=="uherding":
                np.testing.assert_array_equal(new,planned)
                continue
            out=ROOT/"prefixes"/c/method
            out.mkdir(parents=True,exist_ok=True)
            worker.study.save_npz(out/f"{b}.npz",prefix=eligible[bought],chosen=eligible[new],original=eligible[planned],
                                  fraction=f,measured_trust=r,agreement=agreement,chance=chance)
        print(c,b,r,agreement,chance,flush=True)


def fit(i, diagnostic_fields=("fraction","measured_trust","agreement","chance")):
    use_copied_inputs(worker.evaluate.inputs)
    plan=worker.checked_plan(ROOT)
    task=plan["tasks"][i]
    c,m=task["condition"],task["method"]
    noise=plan["noises"][c]
    arrays,eligible,_=worker.load_data(ROOT,plan)
    prior=worker.source.read(ROOT/"inputs/prior_fits.json")
    results=[]
    for b in BUDGETS:
        with np.load(ROOT/"prefixes"/c/m/f"{b}.npz") as fork:
            prefix,new,old=fork["prefix"],fork["chosen"],fork["original"]
            details={k:float(fork[k]) for k in diagnostic_fields}
        ref=worker.source.read(reference(c)/f"budget_{b:04d}/metrics.json")
        def observations(rows):
            oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
            return oracle.query(rows)
        original=np.r_[prefix,old]
        if worker.study.membership_key(original,observations(original))!=ref["membership_key"]:
            raise ValueError("Unmatched native U-Herding model")
        rows=np.r_[prefix,new]
        if len(rows)!=b or len(np.unique(rows))!=b:
            raise ValueError("Wrong acquired prefix")
        y=observations(rows)
        key=worker.study.membership_key(rows,y)
        with worker.lock(ROOT/"locks"/(key+".lock")):
            result=worker.evaluate.checkpoint(ROOT,ROOT/"fits"/task["id"]/f"budget_{b:04d}",plan,task,arrays,
                                              rows,y,eligible[~np.isin(eligible,rows)],prior)
        if result["membership_key"]!=key or result["full_test_count"]!=10000:
            raise ValueError("Mismatched fork classifier")
        results.append(dict(condition=c,method=m,budget=b,seed=0,annotation_sha256=noise["observed_sha256"],
                            shared_prefix=worker.study.membership_key(prefix,y[:len(prefix)]),
                            reference_key=ref["membership_key"],membership_key=key,overlap=len(np.intersect1d(new,old)),
                            u_mlp=ref["classifier_accuracy_percent"],mlp=result["classifier_accuracy_percent"],
                            u_one_nn=ref["accuracy_1nn_percent"],one_nn=result["accuracy_1nn_percent"],**details))
        write(ROOT/"fits"/task["id"]/"pairs.csv",results)


def collect():
    rows=[]
    for path in sorted((ROOT/"fits").glob("*/pairs.csv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    if rows:
        keys={(r["condition"],r["method"],r["budget"]) for r in rows}
        if len(keys)!=len(rows):
            raise ValueError("Duplicate fork")
        for cell in {(r["condition"],r["budget"]) for r in rows}:
            group=[r for r in rows if (r["condition"],r["budget"])==cell]
            if len({(r["shared_prefix"],r["reference_key"],r["annotation_sha256"]) for r in group})!=1:
                raise ValueError("Controls used different prefixes, labels, or reference fit")
        write(ROOT/"pairs.csv",rows)
    print(len(rows),"paired final-batch interventions")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","select","fit","collect"))
    cli.add_argument("index",nargs="?",type=int)
    args=cli.parse_args()
    native.ROOT,native.METHODS=ROOT,METHODS
    if args.action=="prepare":
        native.prepare()
    elif args.action=="select":
        select(args.index)
    elif args.action=="fit":
        fit(args.index)
    else:
        collect()
