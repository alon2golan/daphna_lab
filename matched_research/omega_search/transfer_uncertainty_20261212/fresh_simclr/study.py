"""Calibrated full-pool acquisition on the independent full CIFAR-100 annotation draw."""
import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE=Path(__file__).resolve().parent
LIB=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from weights import check, weights
sys.path.insert(0,str(LIB/"class_mass_transport_20261212"))
from mass_projection import digest, native_posterior
sys.path.insert(0,str(LIB/"directional_label_weight_20261212/fresh_simclr"))

FAMILIES=("pc","max")
RULES=("transfer","point","neighbor")
WORK=Path(tempfile.gettempdir())/"transfer-uncertainty-20261212"
AUDIT=HERE/"geometry.json"


def prepare():
    from acquire_local import CACHE, DATA, checked_inputs, sha
    check()
    WORK.mkdir(exist_ok=True)
    rows,cases=checked_inputs()
    assert len(rows)==45000 and len(cases)==10
    source=LIB/"provisional_agreement_20261212/acquire.py"
    # Import just the archived training-pool neighbor routine. Its remote-only imports
    # are not part of the local adapter.
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="neighbors")
    space={"np":np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),space)
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    near=space["neighbors"](kernel)
    assert near.shape==(len(rows),13) and not np.any(near==np.arange(len(near))[:,None])
    assert np.all(np.diff(np.sort(near,axis=1),axis=1)>0)
    path=WORK/"near.npy"
    np.save(path,near)
    control=json.loads((LIB/"directional_label_weight_20261212/fresh_simclr/replay.json").read_text())
    assert sha(CACHE/"balls.npz")==control["ball_sha256"]
    for name,record in control["parents"].items():
        assert record["matching_selections"]==1400 and sha(DATA/"orders"/(name+".npy"))==record["order_sha256"]
    AUDIT.write_text(json.dumps(dict(parent_replay=control,neighbors_sha256=sha(path),
                         eligible_sha256=sha(DATA/"eligible_rows.npy"),source_sha256=sha(source)),indent=2)+"\n")
    print("Certified neighbor sets and both 1400-label unit controls",flush=True)


def acquire(family,rule,cases):
    import torch
    from acquire_local import CACHE, DATA, ORDERED, checked_inputs, gaussian_batch, publish, sha
    from evaluate_full import native, config
    torch.set_num_threads(2)
    check()
    rows,conditions=checked_inputs()
    audit=json.loads(AUDIT.read_text())
    assert sha(WORK/"near.npy")==audit["neighbors_sha256"] and sha(DATA/"eligible_rows.npy")==audit["eligible_sha256"]
    near=np.load(WORK/"near.npy",mmap_mode="r")
    raw=np.load(DATA/"eligible.npy"); unit=native.norm(raw); cfg=config()
    probability=native_posterior(native.evaluate,cpu=True)
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    parent="probcover" if family=="pc" else "maxherding"
    first=np.load(DATA/"orders"/(parent+".npy"))[:100]
    edges=sparse.load_npz(CACHE/"balls.npz" if family=="pc" else DATA/"unit_positive_edges.npz")
    (HERE/"orders").mkdir(exist_ok=True)
    (HERE/"receipts").mkdir(exist_ok=True)
    name=f"{rule}_{family}"
    for case in (cases or ORDERED):
        draw,label_hash,labels=conditions[case]
        dest=HERE/"orders"/f"{case}_{name}.npz"
        ids=first.copy()
        if dest.exists():
            with np.load(dest) as file:
                ids=file["local"]
                np.testing.assert_array_equal(file["rows"],rows[ids])
                np.testing.assert_array_equal(file["known"],labels[ids])
        np.testing.assert_array_equal(ids[:100],first)
        assert len(ids)%100==0 and len(np.unique(ids))==len(ids)
        if len(ids)==1400:
            continue
        covered=np.zeros(len(rows))
        if family=="pc":
            covered=(edges[ids].getnnz(axis=0)>0).astype(float)
        else:
            for start in range(0,len(ids),24):
                np.maximum(covered,kernel[ids[start:start+24]].max(0),out=covered)
        publish(dest,ids,rows,labels)
        while len(ids)<1400:
            b=len(ids)
            with tempfile.TemporaryDirectory(dir=WORK) as fit_dir:
                p,margin,info=probability(raw,unit,ids,labels[ids],cfg,Path(fit_dir)/"probe")
            if b==100:
                if family=="max":
                    archived=np.load(DATA/"orders"/f"uherding_{case}_{draw}.npy")
                    replay=gaussian_batch(edges,covered.copy(),ids,margin,100)
                else:
                    archived=np.load(DATA/"orders/probcover.npy")
                    replay=gaussian_batch(edges,covered.copy(),ids,np.ones(len(rows)),100)
                np.testing.assert_array_equal(replay,archived[100:200])
            w=weights(p,near,rule)
            eligible=np.ones(len(rows),dtype=bool);eligible[ids]=False
            fallback=not w[eligible].any()
            if fallback:
                w.fill(1.)
            selected=np.asarray(gaussian_batch(edges,covered,ids,w,100))
            assert len(np.unique(selected))==100 and not np.intersect1d(ids,selected).size
            receipt=dict(bank="fresh_simclr",case=case,draw=draw,method=name,before=b,
                annotation_sha256=label_hash,ordered_row_sha256=digest(rows[ids]),observed_label_sha256=digest(labels[ids]),
                posterior_sha256=digest(p),margin_sha256=digest(margin),weight_sha256=digest(w),
                zero_fraction=float(np.mean(w==0)),mean=float(w.mean()),maximum=float(w.max()),
                unit_fallback=fallback,temperature=float(info["temperature"]))
            (HERE/"receipts"/f"{case}_{name}_{b}.json").write_text(json.dumps(receipt)+"\n")
            ids=np.r_[ids,selected]
            publish(dest,ids,rows,labels)
        print(case,name,"1400 selected",flush=True)


def report():
    import score_local as scoring
    files=list(HERE.glob("*_scores.csv"))
    if not files:
        return
    scores=scoring.wide(pd.concat(pd.read_csv(path) for path in files))
    references=scoring.wide(scoring.native.original_checks("cifar"))
    comparisons={f"transfer_{family}":[f"{r}_{family}" for r in ("point","neighbor")] for family in FAMILIES}
    pairs=scoring.compare(scores,references,comparisons,comparisons)
    if len(pairs):
        scoring.write(pairs,HERE/"paired.csv")
        scoring.write(scoring.summarize(pairs),HERE/"summary.csv")
    print(scores.mlp.count(),"native and",scores.one_nn.count(),"nearest-neighbor scores")


if __name__=="__main__":
    command,*args=sys.argv[1:]
    if command=="prepare":
        prepare()
    elif command=="report":
        report()
    else:
        family,rule,*cases=args
        assert family in FAMILIES and rule in RULES
        if command=="score":
            import score_local as scoring
            scoring.HERE=HERE
            scoring.assess(f"{rule}_{family}")
        elif command=="acquire":
            acquire(family,rule,cases)
        else:
            raise ValueError(command)
