"""Read completed native MLP checkpoints; missing references can only lower their final gain."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path("/cs/labs/daphna/tomn/projects/cifar100_barlow_symmetric_confirmation_20261211")
BUDGETS=(100,400,800,1400)
REFS=("maxherding","probcover","uherding","pc_calibrated")
CANDS=("inner_bootstrap_support","outer_bootstrap_support")


def membership(rows, observed):
    h=hashlib.sha256()
    for x in (rows,observed):
        a=np.ascontiguousarray(x,dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_fit(root,condition,method,eligible,labels,sha):
    folder=root/"trajectories"/f"{condition}_{method}"
    group="geometry" if method in ("maxherding","probcover","pc_calibrated") else condition
    order=root/"orders"/group/f"{method}.npz"
    if not order.exists():
        assert not list(folder.glob("budget_*/metrics.json"))
        return {}
    with np.load(order) as h:
        ids=h["rows"][:1400]
        np.testing.assert_array_equal(ids,eligible[h["local"][:1400]])
        assert len(ids)==len(np.unique(ids))==1400
        if group!="geometry":
            np.testing.assert_array_equal(h["known"][:1400],labels[ids])
    csv_rows={}
    if (folder/"accuracy.csv").exists():
        with (folder/"accuracy.csv").open() as f:
            csv_rows={int(r["budget"]):r for r in csv.DictReader(f)}
    scores={}
    for b in BUDGETS:
        path=folder/f"budget_{b:04d}/metrics.json"
        if not path.exists():
            assert b not in csv_rows
            continue
        metric=json.loads(path.read_text())
        key=membership(ids[:b],labels[ids[:b]])
        assert (metric["annotation_budget"],metric["method"],metric["condition"],metric["membership_key"],metric["full_test_count"])==(b,method,condition,key,10000)
        scores[b]=float(metric["classifier_accuracy_percent"])
        assert 0<=scores[b]<=100
        if b in csv_rows:
            r=csv_rows[b]
            assert (r["method"],r["condition"],r["annotation_sha256"],r["membership_key"],r["seed"])==(method,condition,sha,key,"0")
            assert scores[b]==float(r["mlp"])
    return scores


def main():
    fields=("draw","condition","budget",*REFS,*CANDS,"reference_count","missing_references","inner_gain_upper_pp",
            "outer_gain_upper_pp","joint_gain_upper_pp")
    out=csv.DictWriter(sys.stdout,fields,lineterminator="\n")
    out.writeheader()
    pins={(r["draw"],r["condition"]):r["annotation_sha256"] for r in json.loads((ROOT/"annotations.json").read_text())}
    for draw in (1,2):
        root=ROOT/f"draw_{draw}"
        plan=json.loads((root/"plan.json").read_text())
        assert plan["annotation_draw"]==draw and plan["seed"]==0 and plan["epochs"]==300
        ep=root/"inputs/eligible.npy"
        assert hashlib.sha256(ep.read_bytes()).hexdigest()==plan["input_sha256"]["eligible.npy"]
        eligible=np.load(ep)
        for c in ("sym20","sym30","sym40","sym50"):
            n=plan["noises"][c]
            path=Path(n["observed_path"])
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha==pins[draw,c]==n["observed_sha256"]
            labels=np.load(path)
            scores={m:load_fit(root,c,m,eligible,labels,sha) for m in REFS+CANDS}
            for b in BUDGETS:
                known=[m for m in REFS if b in scores[m]]
                row=dict(draw=draw,condition=c,budget=b,reference_count=len(known),
                         missing_references=",".join(m for m in REFS if m not in known))
                row.update({m:scores[m].get(b,"") for m in scores})
                if known:
                    best=max(scores[m][b] for m in known)
                    for m,label in zip(CANDS,("inner","outer")):
                        if b in scores[m]:
                            row[label+"_gain_upper_pp"]=round(scores[m][b]-best,4)
                    if all(b in scores[m] for m in CANDS):
                        row["joint_gain_upper_pp"]=round(min(scores[m][b] for m in CANDS)-best,4)
                out.writerow(row)


if __name__=="__main__":
    main()
