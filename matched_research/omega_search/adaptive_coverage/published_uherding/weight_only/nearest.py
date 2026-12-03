"""Independently score all observed vectors on each verified geometric history."""
import argparse

import numpy as np

from intervention import SUPPORT, UNIT
from study import ROOT, archive, check_anchors, get_oracle, load, order_dir, worker, write_table


def evaluate(method):
    check_anchors()
    plan,arrays,eligible,_=load()
    anchor=order_dir(method,"clean")
    if worker.source.read(anchor/"complete.json")["rows"]!=2000:
        raise ValueError("Need the complete released selection run")
    selected=np.empty(0,dtype=np.int64)
    for b in plan["budgets"]:
        h=archive(anchor/f"query_{b:04d}/history.npz")
        np.testing.assert_array_equal(h["previous"],selected)
        selected=np.r_[selected,h["picked"]]
    if len(np.unique(selected))!=2000:
        raise ValueError("Repeated purchases")
    rows=eligible[selected]
    observed={c:get_oracle(plan,c,eligible).query(rows) for c in plan["noises"]}
    x=worker.a.unit_features(arrays["train.features"][rows])
    test=worker.a.unit_features(arrays["test.features"])
    provenance=worker.source.read(ROOT/"inputs/provenance.json")
    path=provenance["files"]["test.labels"]
    if worker.a.manifests.file_hash(path)!=provenance["sha256"]["test.labels"]:
        raise ValueError("Changed native test labels")
    truth=np.load(path)
    if len(truth)!=10000:
        raise ValueError("Expected full clean test")
    out=[]
    for b in plan["budgets"]:
        _,owner=worker.evaluate.one_nn(x[:b],np.arange(b),test,device="cpu")
        for c,y in observed.items():
            out.append(dict(condition=c,method=method,budget=b,seed=plan["seed"],
                            one_nn=100*np.mean(y[owner]==truth),membership_key=worker.study.membership_key(rows[:b],y[:b]),
                            annotation_sha256=plan["noises"][c]["observed_sha256"]))
    write_table(ROOT/f"geometry_nn_{method}.csv",out)
    print(len(out),"independent CPU cosine scores",method)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=int,choices=[0,1])
    evaluate((SUPPORT,UNIT)[p.parse_args().index])
