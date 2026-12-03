"""Held-out high-noise replication using the frozen acquisition and paired native evaluators."""
import argparse
import csv
from pathlib import Path

import numpy as np

import fresh


ROOT = Path(__file__).resolve().parent
METHODS = ("sqrt_vote_discount_support","vote_discount_support")
CONDITIONS = ("cifar100n","clean","sym50","asym50")
HEADS = fresh.paired.HEADS
TASKS = [("five",head,condition) for head in HEADS for condition in CONDITIONS]
ORIGINAL = dict(zip(METHODS,("cifar100_root_support_20261203","cifar100_residual_support_20261203")))


def setup(method):
    fresh.METHOD = method
    fresh.ROOT = ROOT/method
    fresh.ORIGINAL = fresh.native.PROJECTS/ORIGINAL[method]
    fresh.setup()
    fresh.paired.TASKS = fresh.audit.TASKS = TASKS


def prepare():
    for method in METHODS:
        setup(method)
        fresh.prepare()
        original = fresh.worker.checked_plan(fresh.ORIGINAL)
        src = fresh.worker.source.read(fresh.ORIGINAL/"inputs/provenance.json")
        human = fresh.native.PROJECTS/"cifar100n_expansion_20261129/inputs"
        clean = np.load(src["files"]["train.labels"])
        np.testing.assert_array_equal(clean,np.load(human/"clean.npy"))
        official = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
        if fresh.worker.a.manifests.file_hash(human/"human.npy")!=official:
            raise ValueError("Changed official fixed CIFAR-100N vector")
        for head in HEADS:
            fold = fresh.worker.checked_plan(fresh.ROOT/"orders"/str(head))
            for c in ("clean","cifar100n"):
                old,new = original["noises"][c],fold["noises"][c]
                if old["observed_sha256"]!=new["observed_sha256"] or fresh.worker.a.manifests.file_hash(new["observed_path"])!=old["observed_sha256"]:
                    raise ValueError("Changed clean or official observation vector")
            if fold["noises"]["cifar100n"]["observed_sha256"]!=official:
                raise ValueError("Wrong human condition")
            for c in CONDITIONS[2:]:
                original_sha = original["noises"][c]["observed_sha256"]
                fold_sha = [fresh.worker.checked_plan(fresh.paired.FIVE/str(h))["noises"][c]["observed_sha256"] for h in HEADS]
                if len({original_sha,*fold_sha})!=3 or fold["noises"][c]["observed_sha256"]!=fold_sha[HEADS.index(head)]:
                    raise ValueError("Expected different original, first, and second synthetic draws")


def acquire(method,index):
    kind,head,c = TASKS[index]
    folder = fresh.ROOT/"orders"/str(head)
    fresh.support_run.ROOT = folder
    path = folder/f"{c}_{method}.npz"
    # Fresh synth draws need fresh choices. Recompute immutable clean and human
    # choices once using the original picker and compare all 2,000 to the archive.
    if c not in CONDITIONS[:2] or head==HEADS[0]:
        if not path.exists():
            fresh.support_run.acquire(fresh.native.CONDITIONS.index(c))
    if c in CONDITIONS[:2]:
        regenerated = fresh.ROOT/"orders"/str(HEADS[0])/path.name
        if head==HEADS[0]:
            with np.load(regenerated) as own, np.load(fresh.ORIGINAL/path.name) as archive:
                for k in ("rows","local","known"):
                    np.testing.assert_array_equal(own[k],archive[k])
    fresh.order_for(kind,head,c,np.load(folder/"inputs/eligible.npy"))


def collect(only_nn):
    filename="one_nn.csv" if only_nn else "accuracy.csv"
    gathered=[]
    for method in METHODS:
        setup(method)
        fresh.audit.collect(only_nn,fresh.order_for)
        with (fresh.ROOT/filename).open() as data:
            rows=list(csv.DictReader(data))
        if len(rows)!=40 or {r["method"] for r in rows}!={method}:
            raise ValueError("Expected 40 independently verified records per arm")
        gathered.extend(rows)
    keys=[(r["method"],r["condition"],r["seed"],r["budget"]) for r in gathered]
    if len(set(keys))!=80:
        raise ValueError("Unmatched original four-condition replication")
    target=ROOT/filename
    with target.with_suffix(".tmp").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(gathered[0]),lineterminator="\n")
        writer.writeheader(); writer.writerows(gathered)
    target.with_suffix(".tmp").replace(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","acquire","replay","fit","collect","collect-nn"])
    p.add_argument("index",nargs="?",type=int)
    a=p.parse_args()
    if a.mode=="prepare":
        prepare()
    elif a.mode.startswith("collect"):
        collect(a.mode=="collect-nn")
    else:
        arm,i=divmod(a.index,len(TASKS))
        method=METHODS[arm]; setup(method)
        if a.mode=="acquire":
            acquire(method,i)
        else:
            kind,head,c=TASKS[i]
            fresh.paired.purchased_rows=lambda eligible:fresh.order_for(kind,head,c,eligible)
            fresh.paired.fit(i,a.mode=="replay")
