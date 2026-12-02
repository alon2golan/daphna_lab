"""Verify original all-label ProbCover acquisition digests and native fitted metrics before exporting."""
import argparse
import csv
import json
from pathlib import Path

ACQUISITIONS=Path("/cs/labs/daphna/tomn/projects/cifar100_probcover_all_20261202/runs")
HEADS=Path("/cs/labs/daphna/tomn/projects/cifar100_probcover_heads_20261202")
FIELDS=("condition","method","budget","mlp","one_nn","membership_key","annotation_sha256","seed")


def collect(output):
    plan=json.loads((HEADS/"plan.json").read_text())
    if len(plan["tasks"])!=20 or plan["budgets"]!=list(range(100,2001,100)):
        raise ValueError("Unexpected native plan")
    all_rows=[]
    for task in plan["tasks"]:
        condition,method=task["condition"],task["method"]
        folder=HEADS/"trajectories"/task["id"]
        checks=list(sorted(folder.glob("budget_*/metrics.json")))
        if not checks:
            continue
        with (ACQUISITIONS/condition/method/"metrics.csv").open() as f:
            measured={int(r["budget"]):r for r in csv.DictReader(f)}
        for path in checks:
            r=json.loads(path.read_text())
            b=r["annotation_budget"]
            a=measured[b]
            if (r["condition"]!=condition or r["method"]!=method or r["full_test_count"]!=10000 or
                    r["membership_key"]!=a["membership_key"] or
                    a["annotation_sha256"]!=plan["noises"][condition]["observed_sha256"] or
                    abs(r["accuracy_1nn_percent"]-float(a["one_nn"]))>.021):
                raise ValueError(f"Unverified native checkpoint {path}")
            all_rows.append(dict(condition=condition,method=method,budget=b,mlp=r["classifier_accuracy_percent"],
                                 one_nn=r["accuracy_1nn_percent"],membership_key=r["membership_key"],
                                 annotation_sha256=a["annotation_sha256"],seed=plan["seed"]))
    tmp=output.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    tmp.replace(output)
    print(len(all_rows),"native all-purchased-label checkpoints",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    collect(p.parse_args().output)
