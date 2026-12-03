"""Two MaxHerding weights from the original local graph, with matched native tests."""
import argparse
import csv
from pathlib import Path
import numpy as np

import native
from native import worker
from selector import Continuation
from snapshot_io import use_copied_inputs
from weight import radius_graph, target_weights

P=native.PROJECTS
ROOT=P/"cifar100_residual_support_20261203"
PC=P/"cifar100_probcover_all_20261202"
SPARSE=P/"cifar100_broadcast_margin_20261129/sparse"
HARD="uncovered_support"
SOFT="vote_discount_support"
CASES=native.CONDITIONS
BLIND={HARD}
ACQUISITIONS=[("geometry",HARD), *((c,SOFT) for c in CASES)]


def prepare():
    native.prepare()
    gate=np.load(PC/"verified.npz")
    if (str(gate["source_sha"])!="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
            or worker.a.manifests.file_hash(PC/"edges.npz")!=str(gate["edge_sha"])):
        raise ValueError("Unverified original ProbCover neighborhood graph")
    np.testing.assert_array_equal(np.load(ROOT/"inputs/eligible.npy"),
                                  np.load(P/"cifar100_published_controls_45k_20261129/inputs/global_rows.npy"))
    cache_meta=worker.source.read(SPARSE/"cache/cache.json")
    plan=worker.checked_plan(ROOT)
    if cache_meta["rbf_sha256"]!=worker.source.read(Path(plan["geometry"])/"geometry.json")["files"]["rbf"]["sha256"]:
        raise ValueError("Sparse geometry mismatch")


def history_file(condition,method):
    tag="geometry" if method in BLIND else condition
    return ROOT/f"{tag}_{method}.npz"


def acquire(index):
    cond,method=ACQUISITIONS[index]
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/"inputs/eligible.npy")
    first=np.load(SPARSE/"cache/first.npy")
    with np.load(native.STOCK/"uniform/after_0000.npz") as fixed:
        np.testing.assert_array_equal(first,fixed["local_indices"])
    with np.load(PC/"edges.npz") as edges:
        graph=radius_graph(edges["edges"],len(eligible))
    selected=first.copy()
    if method in BLIND:
        # The hard rule only counts purchased centers.
        known=np.zeros(len(selected),dtype=int)
        oracle=None
    else:
        row=plan["noises"][cond]
        oracle=worker.AcquiredOracle(row["observed_path"],eligible,row["observed_sha256"])
        known=oracle.query(eligible[selected])
    state=Continuation(SPARSE/"cache")
    logs=[]
    boosted=method in ("inner_bootstrap_support","outer_bootstrap_support")
    if boosted:
        from weights import target_weights as original_bootstrap
        similarities=worker.similarity(plan)
    for budget in plan["budgets"][1:]:
        multiplier=original_bootstrap(similarities,selected,known,"bootstrap") if boosted else None
        weights,meta=target_weights(graph,selected,known,method,bootstrap=multiplier)
        chosen,gains=state.query(weights)
        if budget==200:
            dense,expected=worker.study.query(worker.similarity(plan),first,weights)
            np.testing.assert_array_equal(chosen,dense)
            np.testing.assert_allclose(gains/(len(weights)-len(selected)),expected,rtol=2e-12,atol=1e-15)
        selected=np.r_[selected,chosen]
        new=oracle.query(eligible[chosen]) if oracle else np.zeros(len(chosen),dtype=int)
        known=np.r_[known,new]
        if len(np.unique(selected))!=budget:
            raise ValueError("Invalid purchased history")
        logs.append(dict(budget=budget,mean=float(weights.mean()),**meta))
        print(cond,method,logs[-1],flush=True)
    path=history_file(cond,method)
    worker.study.save_npz(path,local=selected,rows=eligible[selected],known=known if method not in BLIND else np.array([],dtype=int))
    worker.write(path.with_suffix(".json"),logs)


def history(cond,method,eligible):
    with np.load(history_file(cond,method)) as h:
        rows=h["rows"]
        np.testing.assert_array_equal(eligible[h["local"]],rows)
        np.testing.assert_array_equal(h["local"][:100],np.load(SPARSE/"cache/first.npy"))
        if len(rows)!=2000 or np.unique(rows).size!=2000:
            raise ValueError("Incomplete history")
        return rows,h["known"]


def fit(i, budgets=None):
    use_copied_inputs(worker.evaluate.inputs)
    plan=worker.checked_plan(ROOT)
    task=plan["tasks"][i]
    arrays,eligible,_=worker.load_data(ROOT,plan)
    rows,known=history(task["condition"],task["method"],eligible)
    noise=plan["noises"][task["condition"]]
    oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    observed=np.empty(0,dtype=np.int64)
    prior=worker.source.read(ROOT/"inputs/prior_fits.json")
    root=ROOT/"trajectories"/task["id"]
    requested = plan["budgets"] if budgets is None else list(budgets)
    if requested != sorted(set(requested)) or not set(requested).issubset(plan["budgets"]):
        raise ValueError("Evaluation budgets must be ordered checkpoints of this acquisition")
    for budget in requested:
        observed=np.r_[observed,oracle.query(rows[len(observed):budget])]
        picked,y=rows[:budget],observed
        if task["method"] not in BLIND:
            np.testing.assert_array_equal(known[:budget],y)
        key=worker.study.membership_key(picked,y)
        with worker.lock(ROOT/"fit_locks"/f"{key}.lock"):
            score=worker.evaluate.checkpoint(ROOT,root/f"budget_{budget:04d}",plan,task,arrays,picked,y,
                                             eligible[~np.isin(eligible,picked)],prior)
        if score["membership_key"]!=key or score["full_test_count"]!=10000:
            raise ValueError("Mismatched classifier fit")
        print(task["id"],budget,score["classifier_accuracy_percent"],flush=True)
    if requested == plan["budgets"]:
        worker.write(root/"trajectory.json",dict(task,budgets=len(requested)))


def collect():
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/"inputs/eligible.npy")
    out=[]
    for task in plan["tasks"]:
        root=ROOT/"trajectories"/task["id"]
        scores=sorted(root.glob("budget_*/metrics.json"))
        if not scores:
            continue
        c,m=task["condition"],task["method"]
        rows,known=history(c,m,eligible)
        noise=plan["noises"][c]
        y=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
        if m not in BLIND:
            np.testing.assert_array_equal(known,y)
        for path in scores:
            b=int(path.parent.name.split("_")[-1])
            r=worker.source.read(path)
            key=worker.study.membership_key(rows[:b],y[:b])
            if (r["id"],r["annotation_budget"],r["full_test_count"],r["membership_key"])!=(task["id"],b,10000,key):
                raise ValueError(path)
            out.append(dict(condition=c,method=m,budget=b,seed=plan["seed"],mlp=r["classifier_accuracy_percent"],
                            one_nn=r["accuracy_1nn_percent"],membership_key=key,annotation_sha256=noise["observed_sha256"]))
    if out:
        target=ROOT/"accuracy.csv"
        with target.with_suffix(".tmp").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        target.with_suffix(".tmp").replace(target)
    print(len(out),"verified checkpoints")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","acquire","fit","collect"))
    parser.add_argument("index",type=int,nargs="?")
    variant=parser.add_mutually_exclusive_group()
    variant.add_argument("--square-root", action="store_true",
                         help="Compress target weights after residual support is summed.")
    variant.add_argument("--mixture", action="store_true",
                         help="Compare the observed rival concentration to an even mixture.")
    variant.add_argument("--bootstrap", action="store_true",
                         help="Insert the original 1+u weight before or after the radius sum.")
    args=parser.parse_args()
    if args.square_root:
        ROOT=P/"cifar100_root_support_20261203"
        HARD,SOFT="sqrt_uncovered_support","sqrt_vote_discount_support"
        BLIND={HARD}
        ACQUISITIONS=[("geometry",HARD), *((c,SOFT) for c in CASES)]
    if args.mixture:
        ROOT=P/"cifar100_rival_mix_20261203"
        HARD,SOFT="half_mix_support","rival_mix_support"
        BLIND=set()
        ACQUISITIONS=[(c,m) for c in CASES for m in (HARD,SOFT)]
    if args.bootstrap:
        ROOT=P/"cifar100_uncertain_uncovered_20261203"
        HARD,SOFT="outer_bootstrap_support","inner_bootstrap_support"
        BLIND=set()
        ACQUISITIONS=[(c,m) for c in CASES for m in (HARD,SOFT)]
    native.ROOT=ROOT
    native.METHODS=(HARD,SOFT)
    if args.mode=="prepare":
        prepare()
    elif args.mode=="acquire":
        acquire(args.index)
    elif args.mode=="fit":
        fit(args.index)
    else:
        collect()
