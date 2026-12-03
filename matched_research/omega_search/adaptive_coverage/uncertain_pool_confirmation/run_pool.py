"""Two independent pool/draw replications of the two uncertainty placements."""
import argparse
import csv
from pathlib import Path

import confirm_pool as original
from nearest import write


ROOT = Path(__file__).resolve().parent
SAVED = original.native.PROJECTS / "cifar100_support_pool_confirm_20261203"
ARMS = ("outer_bootstrap_support","inner_bootstrap_support")
BASE = ("maxherding","bootstrap","uncovered_support","vote_discount_support")
KEY = ("pool_seed","condition","method","budget")


def export():
    with (SAVED/"one_nn.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] in BASE]
    available = list(BASE)
    for name, arms in (("candidate",ARMS),("uherding",("uherding",))):
        path = ROOT/name/"one_nn.csv"
        if path.exists():
            with path.open() as f:
                rows.extend(csv.DictReader(f))
            available.extend(arms)
    if not set(ARMS).issubset(available):
        raise ValueError("Candidate trajectories have not been exported yet")
    keys = {tuple(r[k] for k in KEY) for r in rows}
    wanted = {(str(seed),c,m,str(b)) for seed,_ in original.POOLS for c in original.CASES
              for m in available for b in original.BUDGETS}
    if keys != wanted or len(rows)!=len(keys):
        raise ValueError("Duplicate or missing pooled comparisons")
    for seed,_ in original.POOLS:
        for c in original.CASES:
            cell = [r for r in rows if r["pool_seed"]==str(seed) and r["condition"]==c]
            first = [r for r in cell if r["budget"]=="100"]
            if (len({r["annotation_sha256"] for r in cell})!=1 or len({r["membership_key"] for r in first})!=1
                    or len({round(float(r["one_nn"]),4) for r in first})!=1):
                raise ValueError(f"Unmatched warm start or noise for {seed} {c}")
    write(ROOT/"one_nn.csv",rows)
    print(len(rows),"paired subpool rows",flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm",choices=("candidate","uherding","export","preflight"))
    cli.add_argument("index",type=int,nargs="?")
    args=cli.parse_args()
    if args.arm=="preflight":
        for rep in range(len(original.POOLS)):
            _, rows, _, plan, graph, matrix, truth = original.inputs(rep)
            if len(rows)!=40000 or graph.shape!=matrix.shape or len(truth)!=10000 or set(plan["noises"])!=set(original.CASES):
                raise ValueError("Unmatched 40k input or evaluation grid")
        print("Verified both 40k study imports and input banks",flush=True)
    elif args.arm=="export":
        export()
    else:
        original.ROOT=ROOT/args.arm
        original.ARMS=ARMS if args.arm=="candidate" else ("uherding",)
        if args.index is None:
            original.collect()
            export()
        else:
            original.run(args.index)
