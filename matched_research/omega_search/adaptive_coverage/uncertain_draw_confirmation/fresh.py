"""Independent annotations, purchases and native heads for H(j) times 1+u(j)."""
import argparse
from pathlib import Path

import numpy as np

import fixed_confirm as audit
import native
import run_confirm as paired
import support_run
from native import worker


ROOT = Path(__file__).resolve().parent
METHOD = "outer_bootstrap_support"
ORIGINAL = native.PROJECTS / "cifar100_uncertain_uncovered_20261203"


def setup():
    paired.ROOT, paired.ORIGINAL, paired.METHOD = ROOT, ORIGINAL, METHOD
    paired.TASKS = audit.TASKS
    audit.ROOT, audit.METHOD = ROOT, METHOD
    native.METHODS = (METHOD,)
    support_run.BLIND = set()
    support_run.ACQUISITIONS = [(c, METHOD) for c in native.CONDITIONS]


def prepare():
    paired.prepare()
    for head in paired.HEADS:
        folder = ROOT / "orders" / str(head)
        folder.mkdir(parents=True, exist_ok=True)
        native.ROOT = support_run.ROOT = folder
        support_run.prepare()
        plan = worker.checked_plan(folder)
        fresh = worker.checked_plan(paired.FIVE / str(head))
        np.testing.assert_array_equal(np.load(folder/"inputs/eligible.npy"),
                                      np.load(paired.FIVE/str(head)/"inputs/eligible.npy"))
        for c in native.CONDITIONS:
            same = (plan["noises"][c]["observed_sha256"] == fresh["noises"][c]["observed_sha256"])
            if same != (c in ("clean","cifar100n")):
                raise ValueError("Unexpected original/confirmation annotation identity")
        plan["noises"] = fresh["noises"]
        worker.write(folder/"plan.json", plan)


def order_for(kind, seed, condition, eligible):
    head = paired.HEADS[paired.SEEDS.index(seed)] if kind=="primary" else seed
    folder = ROOT / "orders" / str(head)
    source = ORIGINAL if condition in ("clean","cifar100n") else folder
    with np.load(source/f"{condition}_{METHOD}.npz") as saved:
        rows, local, known = saved["rows"], saved["local"], saved["known"]
    np.testing.assert_array_equal(eligible[local], rows)
    with np.load(native.STOCK/"uniform/after_0000.npz") as warm:
        np.testing.assert_array_equal(local[:100],warm["local_indices"])
    if rows.shape!=(2000,) or len(np.unique(rows))!=2000:
        raise ValueError("Missing fresh acquisitions")
    noise = worker.checked_plan(folder)["noises"][condition]
    _, dest = paired.roots(kind, seed)
    if worker.checked_plan(dest)["noises"][condition]["observed_sha256"] != noise["observed_sha256"]:
        raise ValueError("Candidate selection and evaluator received different annotation draws")
    oracle = worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    np.testing.assert_array_equal(known,oracle.query(rows))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","acquire","replay","fit","collect","collect-nn"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    setup()
    if args.action == "prepare":
        prepare()
    elif args.action == "acquire":
        rep, i = divmod(args.index, len(native.CONDITIONS))
        c, head = native.CONDITIONS[i], paired.HEADS[rep]
        support_run.ROOT = ROOT/"orders"/str(head)
        if c not in ("clean","cifar100n"):
            support_run.acquire(i)
        order_for("five",head,c,np.load(support_run.ROOT/"inputs/eligible.npy"))
    elif args.action in ("fit","replay"):
        kind, seed, condition = paired.TASKS[args.index]
        paired.purchased_rows = lambda eligible: order_for(kind,seed,condition,eligible)
        paired.fit(args.index,args.action=="replay")
    else:
        audit.collect(args.action=="collect-nn",order_for)
