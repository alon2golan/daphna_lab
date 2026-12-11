"""Incremental third-arm evaluation using archived/native heads and the paired pilot's caches."""
import argparse
import csv

import numpy as np

import evaluation as base

ARM = "gaussian_balanced_coverage"


def tasks(bank):
    return [(c,ARM) for c in (base.CONDITIONS if bank == "imagenet50" else (*base.CONDITIONS,"cifar100n"))]


def collect(bank):
    root = base.CAMPAIGN / bank
    with (root/"accuracy.csv").open() as f:
        reference = {(r["condition"],r["method"],int(r["budget"])):r for r in csv.DictReader(f)}
    scored, pairs = [], []
    for condition, method in tasks(bank):
        with np.load(root/"evaluation/orders"/condition/(method+".npz")) as data:
            ids, known = data["rows"],data["known"]
        with (root/"evaluation/trajectories"/f"{condition}_{method}"/"accuracy.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["budget"]) for r in rows] == list(base.BUDGETS)
        for r,b in zip(rows,base.BUDGETS):
            assert (r["method"],r["condition"],r["seed"]) == (method,condition,"0")
            assert r["membership_key"] == base.worker.study.membership_key(ids[:b],known[:b])
            assert int(r["test_count"]) == (2500 if bank == "imagenet50" else 10000)
            scored.append(dict(bank=bank, **r))
            for ref in base.ARMS:
                a = reference[condition,ref,b]
                assert (a["annotation_sha256"],a["test_count"],a["seed"],a["bank"]) == (r["annotation_sha256"],r["test_count"],r["seed"],bank)
                pairs.append(dict(bank=bank,condition=condition,method=method,reference=ref,budget=b,seed=0,
                                  mlp=r["mlp"],reference_mlp=a["mlp"],mlp_gain=float(r["mlp"])-float(a["mlp"]),
                                  one_nn=r["one_nn"],reference_one_nn=a["one_nn"],one_nn_gain=float(r["one_nn"])-float(a["one_nn"])))
    base.save_csv(root/"gaussian_accuracy.csv",scored)
    base.save_csv(root/"gaussian_paired.csv",pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=base.ARCHIVE)
    parser.add_argument("stage", choices=("prepare","fit","collect"))
    parser.add_argument("index", type=int, nargs="?")
    a = parser.parse_args()
    base.tasks = tasks
    if a.stage == "prepare":
        base.prepare(a.bank)
    elif a.stage == "fit":
        base.fit(a.bank,a.index)
    else:
        collect(a.bank)
