"""Plain ProbCover with all purchases retained; optional bootstrap target weights."""
import argparse
import ast
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from deep_al.vast_noisy.herding20261119 import worker
from deep_al.vast_noisy.submission20261019 import adapters


P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P/"cifar100_probcover_all_20261202"
PUB = P/"cifar100_published_controls_45k_20261129"
BASE = P/"cifar100_herding_20261119/study"
HUMAN = P/"cifar100n_expansion_20261129/inputs"
INPUT = PUB/"inputs"
PC_SHA = "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
LOADER_SHA = "4f39a05b230490f0d1720c39ac55bd5793461dd039d4e52cf0b521955a69ac79"
WEIGHTS_SHA = "b1691b5cb2dc26c072434e7be627a8d11f9783417279b63ec17d62c6ecb29deb"
CONDITIONS = ("cifar100n","sym30","asym50","sym50","clean","asym30","sym20","asym20","sym40","asym40")
TASKS = [(c,m) for c in CONDITIONS for m in ("probcover","additive_probcover")]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def module(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source digest mismatch {path}")
    spec = importlib.util.spec_from_file_location(path.stem,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inputs():
    meta = json.loads((INPUT/"inputs.json").read_text())
    labels = np.load(P/"cifar_matched_npc_20261127/inputs/train_targets.npy")
    np.testing.assert_array_equal(np.load(HUMAN/"clean.npy"),labels)
    if sha(HUMAN/"human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Unexpected human annotations")
    eligible = np.load(INPUT/"global_rows.npy")
    np.testing.assert_array_equal(eligible, np.load(BASE/"inputs/eligible.npy"))
    np.testing.assert_array_equal(np.load(INPUT/"cifar100n.npy"),np.load(HUMAN/"human.npy")[eligible])
    np.testing.assert_array_equal(np.load(INPUT/"train_targets.npy"),labels[eligible])
    for key in ("train_features","test_features","test_targets"):
        if sha(INPUT/(key+".npy")) != meta["bank_sha256"][key]:
            raise ValueError(f"Changed input {key}")
    return eligible,meta


def selectors():
    pc_file = PUB/"sources/prob_cover.py"
    if sha(pc_file) != PC_SHA:
        raise ValueError("ProbCover selector source changed")
    source = pc_file.read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=="ProbCover")
    loader = module(PUB/"sources/features.py",LOADER_SHA)
    loader.DATASET_FEATURES_DICT["train"]["CIFAR100"]=str(INPUT/"train_features.npy")
    ns=dict(np=np,torch=torch,pd=pd,ds_utils=loader)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(pc_file),"exec"),ns)
    src = ast.get_source_segment(source,next(f for f in cls.body if f.name=="select_samples"))
    old = "np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    if src.count(old) != 1:
        raise ValueError("Unexpected published selection expression")
    src=src.replace(old,"np.bincount(cur_df.x, weights=self.omega[cur_df.y.to_numpy()], minlength=len(self.relevant_indices))")
    exec(compile(src,"<ProbCover with target weights>","exec"),ns)
    return ns["ProbCover"],ns["select_samples"]


def save_npz(path, **kw):
    temp=path.with_suffix(".tmp.npz")
    np.savez(temp,**kw)
    os.replace(temp,path)


def query(released,fn,edges,history,omega):
    n=len(omega)
    unlabeled=np.setdiff1d(np.arange(n),history)
    order=np.r_[history,unlabeled]
    inverse=np.argsort(order)
    x,y=inverse[edges[0]],inverse[edges[1]]
    # Match the row-major mask.nonzero() output of the original GPU cdist.
    sorted_edges=np.lexsort((y,x))
    obj=SimpleNamespace(lSet=history,uSet=unlabeled,budgetSize=100,relevant_indices=order,
                        graph_df=pd.DataFrame(dict(x=x[sorted_edges],y=y[sorted_edges])),omega=omega[order])
    with open(os.devnull,"w") as sink,redirect_stdout(sink):
        picked,_=(fn if fn is not None else released.select_samples)(obj)
    if len(np.unique(picked)) != 100 or np.intersect1d(history,picked).size:
        raise ValueError("Released selector proposed a repeated acquisition")
    return picked


def prepare():
    eligible,_=inputs()
    original,modified=selectors()
    obj=original(dict(DATASET=dict(NAME="CIFAR100"),RNG_SEED=0),np.array([],int),np.arange(len(eligible)),100,.65)
    edges=obj.graph_df[["x","y"]].to_numpy(dtype=np.int32).T.copy()
    save_npz(ROOT/"edges.npz",edges=edges)
    unit=np.ones(len(eligible))
    history=np.array([],int)
    for b in range(100,2001,100):
        picks=query(original,None,edges,history,unit)
        np.testing.assert_array_equal(query(original,modified,edges,history,unit),picks)
        history=np.r_[history,picks]
        for c in CONDITIONS:
            path=PUB/"runs"/c/"probcover/fits"/f"{b:05d}"/"global_history.npz"
            with np.load(path) as a:
                np.testing.assert_array_equal(eligible[history],a["global_rows"])
        print("Verified released order and unit intervention",b,flush=True)
    save_npz(ROOT/"verified.npz",local_indices=history,edge_sha=sha(ROOT/"edges.npz"),source_sha=PC_SHA)


def trajectory(index):
    c,method=TASKS[index]
    eligible,meta=inputs()
    original,weighted=selectors()
    with np.load(ROOT/"verified.npz") as gate:
        if str(gate["edge_sha"])!=sha(ROOT/"edges.npz") or str(gate["source_sha"])!=PC_SHA: raise ValueError("Missing graph identity gate")
        base_order=gate["local_indices"]
    with np.load(ROOT/"edges.npz") as f: edges=f["edges"]
    weights=module(P/"cifar100_npc_bootstrap_weight_45k_20261129/code/weights.py",WEIGHTS_SHA)
    plan=worker.checked_plan(BASE)
    matrix=worker.similarity(plan) if method=="additive_probcover" else None
    source=meta["annotations"][c]
    observed=np.load(INPUT/(c+".npy"))
    if sha(INPUT/(c+".npy"))!=source["subset_sha256"] or sha(Path(source["full"]))!=source["full_sha256"]:
        raise ValueError("Unmatched annotation vector")
    np.testing.assert_array_equal(observed,np.load(source["full"])[eligible])
    train=adapters.unit_features(np.load(INPUT/"train_features.npy"))
    test=adapters.unit_features(np.load(INPUT/"test_features.npy"))
    truth=np.load(INPUT/"test_targets.npy")
    out=ROOT/"runs"/c/method
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    history=np.array([],int)
    for b in range(100,2001,100):
        if method=="probcover":
            history=base_order[:b]
        else:
            omega=(weights.target_weights(matrix,history,observed[history],"bootstrap")
                   if history.size else np.ones(len(eligible)))
            history=np.r_[history,query(original,weighted,edges,history,omega)]
        if b==100: np.testing.assert_array_equal(base_order[:100],history)
        y=observed[history]
        z,_=worker.evaluate.one_nn(train[history],y,test,device="cpu")
        accuracy=100*np.mean(z==truth)
        if method=="probcover":
            baseline=json.loads((PUB/"runs"/c/"probcover/fits"/f"{b:05d}"/"paired_metrics.json").read_text())
            if abs(accuracy-baseline["one_nn_all"])>.021: raise ValueError("Unmatched baseline score")
        rows.append(dict(condition=c,method=method,budget=b,one_nn=accuracy,annotation_sha256=source["full_sha256"],
                         membership_key=worker.study.membership_key(eligible[history],y),test_count=len(truth),seed=0))
        with (out/"metrics.tmp").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
        (out/"metrics.tmp").replace(out/"metrics.csv")
        print(c,method,b,accuracy,flush=True)
    save_npz(out/"history.npz",global_rows=eligible[history],observed_labels=observed[history],local_indices=history)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["prepare",*map(str,range(len(TASKS)))])
    args=p.parse_args()
    prepare() if args.task=="prepare" else trajectory(int(args.task))
