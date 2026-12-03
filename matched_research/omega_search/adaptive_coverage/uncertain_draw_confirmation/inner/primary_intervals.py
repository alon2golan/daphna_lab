"""Reuse the outer study's class-stratified test-image intervals on two fixed draws."""
import csv
from pathlib import Path

import numpy as np
import intervals as outer


ROOT = Path(__file__).resolve().parent
INNER = "inner_bootstrap_support"
HARD = "uncovered_support"
OUTER = "outer_bootstrap_support"
PC = "probcover"
METHODS = [INNER, *outer.REFS, HARD, OUTER, PC]


def main():
    source = outer.worker.source.read(outer.BASE/str(outer.DRAWS[0])/"inputs/provenance.json")
    for key in ("test.labels", "test.sample_ids"):
        if outer.worker.a.manifests.file_hash(source["files"][key]) != source["sha256"][key]:
            raise ValueError("Changed test targets or order")
    truth,ids = (np.load(source["files"][key]) for key in ("test.labels","test.sample_ids"))
    if len(np.unique(ids)) != 10000 or not np.array_equal(np.bincount(truth), np.repeat(100,100)):
        raise ValueError("Expected balanced clean test set")
    scores = {}
    native = {INNER:ROOT, HARD:outer.HARD, OUTER:outer.ROOT, PC:outer.PROJECTS/"cifar100_fresh_plain_pc_20261203"}
    for draw in outer.DRAWS:
        expected = outer.worker.checked_plan(outer.BASE/str(draw))["noises"]["asym40"]["observed_sha256"]
        for m in METHODS:
            folder = native[m]/"primary"/str(draw) if m in native else outer.BASE/str(draw)
            target = folder/("asym40.csv" if m in native else "native.csv")
            with target.open() as f:
                rows = [r for r in csv.DictReader(f) if r["method"]==m and r["condition"]=="asym40"]
            if {r["annotation_sha256"] for r in rows} != {expected}:
                raise ValueError("Mismatched primary annotation vector")
            scores[m,draw] = outer.scores(folder,m,rows,truth,ids)
    rows = []
    for ref in METHODS[1:]:
        paired = {draw:scores[INNER,draw]-scores[ref,draw] for draw in outer.DRAWS}
        paired["two_fixed_draws"] = np.mean(list(paired.values()),axis=0)
        for draw,delta in paired.items():
            for metric, values in zip(("mlp","one_nn"),delta.transpose(1,0,2)):
                mean,lo,hi = outer.stratified_interval(values,truth)
                rows.append(dict(noise_draw=draw,method=INNER,reference=ref,metric=metric,budgets=len(outer.BUDGETS),
                                 test_images=len(truth),mean_pp=mean,lower_95_pp=lo,upper_95_pp=hi))
    outer.write(ROOT/"paired_intervals.csv",rows)
    print(len(rows),"class-stratified test-image intervals conditional on the two fixed draws")


if __name__ == "__main__":
    main()
