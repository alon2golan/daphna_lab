"""Paired clean-test-image intervals across the two prospective asym40 curves."""
import csv
from pathlib import Path

import numpy as np

from native import PROJECTS
from paired_intervals import BUDGETS, correct, stratified_interval, worker, write


ROOT = Path(__file__).resolve().parent
BASE = PROJECTS/"cifar100_asym40_confirmation_20261202"
HARD = PROJECTS/"cifar100_support_head_confirm_20261203"
DRAWS = (20261231,20270101)
ARMS = ("uncovered_support","outer_bootstrap_support")
REFS = ("maxherding","uherding","bootstrap")


def scores(root, method, rows, truth, ids):
    table = {int(row["budget"]): row for row in rows}
    if (len(table) != len(rows) or not set(BUDGETS).issubset(table)
            or any(row["method"] != method or row["condition"] != "asym40" or int(row["seed"]) != 0 for row in rows)):
        raise ValueError(f"Incomplete paired curve for {method}")
    folder = root/"trajectories"/f"asym40_{method}"
    return np.stack([correct(folder,table[budget],truth,ids) for budget in BUDGETS])


def main():
    source = worker.source.read(BASE/str(DRAWS[0])/"inputs/provenance.json")
    for key in ("test.labels","test.sample_ids"):
        if worker.a.manifests.file_hash(source["files"][key]) != source["sha256"][key]:
            raise ValueError("Test labels or sample order differ from the original")
    truth, ids = (np.load(source["files"][key]) for key in ("test.labels","test.sample_ids"))
    if np.unique(ids).size != 10000 or np.unique(truth,return_counts=True)[1].tolist() != [100]*100:
        raise ValueError("Unmatched CIFAR-100 test set")
    pairs = [(a, r) for a in ARMS for r in REFS] + [(ARMS[1],ARMS[0])]
    across = {pair: [] for pair in pairs}
    out = []

    def record(draw, pair, delta):
        for metric, values in zip(("mlp","one_nn"), delta.transpose(1,0,2)):
            mean, low, high = stratified_interval(values, truth)
            out.append(dict(noise_draw=draw,method=pair[0],reference=pair[1],metric=metric,
                            budgets=len(BUDGETS),test_images=len(truth),mean_pp=mean,
                            lower_95_pp=low,upper_95_pp=high))

    for draw in DRAWS:
        data = {}
        hashes = set()
        for method in (*REFS,*ARMS):
            if method in REFS:
                path = BASE/str(draw)/"native.csv"
                directory = BASE/str(draw)
            else:
                directory = (HARD if method == ARMS[0] else ROOT)/"primary"/str(draw)
                path = directory/"asym40.csv"
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if r["method"] == method and r["condition"] == "asym40"]
            hashes.update(row["annotation_sha256"] for row in rows)
            data[method] = scores(directory,method,rows,truth,ids)
        plan = worker.checked_plan(BASE/str(draw))
        if hashes != {plan["noises"]["asym40"]["observed_sha256"]}:
            raise ValueError("Differently paired noise vectors")
        for pair in pairs:
            difference = data[pair[0]]-data[pair[1]]
            record(draw,pair,difference)
            across[pair].append(difference)
    for pair, differences in across.items():
        record("two_fixed_draws",pair,np.mean(differences,axis=0))
    write(ROOT/"paired_intervals.csv",out)
    print(len(out),"paired test-image intervals for two fixed draws and their mean",flush=True)


if __name__ == "__main__":
    main()
