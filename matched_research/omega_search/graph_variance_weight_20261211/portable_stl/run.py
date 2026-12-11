"""STL-10 matched acquisition from verified sources with CPU as the calculation device."""
import argparse
import ast
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from bank import CACHE, DATA, ORIGINAL, ROOT, digest
sys.path.insert(0, str(ROOT.parent))
from selector import coordinates, normalized_graph, direct_order, transformed, weights

BUDGETS = tuple(range(100, 1401, 100))
CASES = ("clean", *(f"sym{r}_draw{d}" for d in (21, 22) for r in (20, 30, 40, 50)))
PC_SOURCE = "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
LOCAL_SOURCE = ROOT.parents[1] / "probcover_all/run.py"


def definition(source, name):
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    return ast.get_source_segment(source, node)


def published_source(key):
    info = json.loads((ORIGINAL / "source_replay.json").read_text())
    local = Path("/private/tmp") / ("stl10-official-" + key.split("/")[-1] + "-20261211.py")
    if not local.exists() or digest(local) != info["pins"][key]:
        import urllib.request
        url = f'https://raw.githubusercontent.com/BorealisAI/uherding/{info["commit"]}/deep-al/pycls/{key}.py'
        src = urllib.request.urlopen(url).read()
        assert hashlib.sha256(src).hexdigest() == info["pins"][key]
        local.write_bytes(src)
    return local.read_text()


def published_max():
    """Keep the released greedy implementation, replacing only its weight expression."""
    ns = dict(np=np, torch=torch, time=time)
    herding = published_source("al/herding")
    for code, name in ((herding, "compute_norm"), (herding, "RBFKernel"),
                       (published_source("utils/metrics"), "compute_coverage"), (herding, "select_samples")):
        exec(compile(definition(code, name), f"<pinned {name}>", "exec"), ns)
    max_original = ns["select_samples"]
    unit_expr = "torch.ones(1, len(self.relevant_indices)).float().to(self.device)"
    func = definition(herding, "select_samples")
    assert func.count(unit_expr) == 1
    exec(compile(func.replace(unit_expr, "self.target_weights"), "<MaxHerding with graph target weights>", "exec"), ns)
    max_weighted = ns["select_samples"]
    return ns["RBFKernel"]("cpu"), max_original, max_weighted


def max_batch(fn, rbf, zz, kernel, hist, score):
    rest = np.setdiff1d(np.arange(len(zz)), hist)
    relevant = np.r_[hist, rest]
    kk = kernel[relevant][:, relevant]
    obj = SimpleNamespace(kernel_all=kk, kernel_la=kk[:len(hist)], lSet=hist,
                          relevant_indices=relevant, total_uSet=rest, budgetSize=100, device="cpu",
                          kernel_fn=rbf, relevant_features=zz[relevant],
                          target_weights=torch.from_numpy(score[relevant].astype(np.float32))[None, :])
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        picked, leftover = fn(obj)
    np.testing.assert_array_equal(leftover, np.setdiff1d(rest, picked))
    return picked


def acquire():
    z = np.ascontiguousarray(unit(np.load(DATA / "train_features.npy")))
    assert z.shape == (5000, 512)
    rbf, max_original, max_weighted = published_max()
    zz = torch.from_numpy(z)
    kernel = rbf.compute_kernel(zz, zz, 1., batch_size=1024).contiguous()
    coords, eigen = coordinates(normalized_graph(kernel.numpy()), 10)
    pc_file = Path(os.environ.get("GRAPH_WEIGHT_PC_SOURCE", "/private/tmp/gv-local-simclr-20261211/prob_cover.py"))
    assert digest(pc_file) == PC_SOURCE
    pc_text = definition(pc_file.read_text(), "select_samples")
    degree = "np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    assert pc_text.count(degree) == 1
    pc_ns = dict(np=np, pd=pd, SimpleNamespace=SimpleNamespace, os=os, redirect_stdout=redirect_stdout)
    exec(compile(pc_text, "<original ProbCover>", "exec"), pc_ns)
    pc_original = SimpleNamespace(select_samples=pc_ns["select_samples"])
    exec(compile(pc_text.replace(degree, "np.bincount(cur_df.x, weights=self.omega[cur_df.y.to_numpy()], minlength=len(self.relevant_indices))"),
                 "<ProbCover with graph target weights>", "exec"), pc_ns)
    pc_weighted = pc_ns["select_samples"]
    assert digest(LOCAL_SOURCE) == "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17"
    exec(compile(definition(LOCAL_SOURCE.read_text(), "query"), "<original bank query ordering>", "exec"), pc_ns)
    edges = np.asarray(np.nonzero(torch.cdist(zz, zz).numpy() < .65))
    orders = CACHE / "orders"
    orders.mkdir(exist_ok=True)
    audit = {"eigenspace":eigen, "radius":.65, "pc_edges":int(edges.shape[1]), "cpu":True, "orders":{}}
    for method in ("spectral_direct", "probcover", "spectral_pc", "maxherding", "spectral_max"):
        dest = orders / (method + ".npy")
        start_at = time.monotonic()
        if method == "spectral_direct":
            hist = direct_order(coords, 1400)
        else:
            hist = np.empty(0,int)
            for b in BUDGETS:
                score = weights(coords, transformed(coords, hist)) if method.startswith("spectral") else np.ones(5000)
                if method in ("probcover", "spectral_pc"):
                    fn = pc_weighted if method == "spectral_pc" else None
                    try:
                        picked = pc_ns["query"](pc_original, fn, edges, hist, score)
                    except (ValueError, AssertionError):
                        covered = np.unique(edges[1,np.isin(edges[0],hist)])
                        if len(z) - len(covered) >= 100:
                            raise
                        audit.setdefault("terminated",{})[method] = dict(last_complete=len(hist), uncovered=len(z)-len(covered))
                        break
                else:
                    picked = max_batch(max_original if method == "maxherding" else max_weighted,
                                       rbf, zz, kernel, hist, score)
                    if method == "maxherding" and b == 100:
                        np.testing.assert_array_equal(picked, max_batch(max_weighted, rbf, zz, kernel, hist, score))
                hist = np.r_[hist, picked]
                assert len(np.unique(hist)) == len(hist) == b
            assert len(hist) > 0
        np.save(dest, hist)
        audit["orders"][method] = dict(count=len(hist), sha256=digest(dest))
        print(method, "selected", len(hist), "seconds", round(time.monotonic()-start_at,1), flush=True)
    (ROOT / "orders.json").write_text(json.dumps(audit,indent=2)+"\n")


def unit(x):
    return x / np.linalg.norm(x, axis=1,keepdims=True)


def vector(condition):
    name = "train_targets" if condition == "clean" else condition
    filename = DATA / (name+".npy")
    pin = json.loads((ORIGINAL/"manifest.json").read_text())["files"][name]
    assert digest(filename) == pin
    return np.load(filename), pin


def membership_hash(rows, labels):
    h = hashlib.sha256()
    for values in (rows, labels):
        a = np.ascontiguousarray(values, dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def nearest_predictions(x, test, hist):
    nearest = {b:np.empty(len(test),dtype=int) for b in BUDGETS if b<=len(hist)}
    for start in range(0,len(test),256):
        block = test[start:start+256] @ x[hist].T
        for b, indices in nearest.items():
            indices[start:start+len(block)] = hist[block[:, :b].argmax(axis=1)]
    return nearest


def score():
    x, test = [unit(np.load(DATA/(split+"_features.npy"))) for split in ("train","test")]
    truth = np.load(DATA / "test_targets.npy")
    assert len(truth) == 8000
    raw = []
    audit = json.loads((ROOT/"orders.json").read_text())
    for method, check in audit["orders"].items():
        file = CACHE/"orders"/(method+".npy")
        assert digest(file) == check["sha256"]
        hist = np.load(file)
        assert check["count"] == len(hist) == len(np.unique(hist))
        nearest = nearest_predictions(x, test, hist)
        for c in CASES:
            y,h=vector(c)
            for b,idx in nearest.items():
                raw.append(dict(method=method,condition=c.split("_")[0],draw=-1 if c=="clean" else int(c.split("draw")[1]),
                                seed=0,budget=b,metric="one_nn",annotation_sha256=h,test_count=len(test),
                                membership_sha256=membership_hash(hist[:b], y[hist[:b]]),
                                accuracy=100*np.mean(y[idx]==truth)))
    a=pd.DataFrame(raw)
    a.to_csv(ROOT/"accuracy.csv",index=False,float_format="%.6f")
    summarize(a)


def summarize(a):
    keys=["condition","draw","seed","budget","annotation_sha256","metric"]
    w=a.pivot(index=keys,columns="method",values="accuracy")
    rows=[]
    for m,parent in (("spectral_max","maxherding"),("spectral_pc","probcover"),("spectral_direct",None)):
        refs={"max_and_probcover":["maxherding","probcover"]}
        if parent:refs.update(matched_parent=[parent],strongest_with_direct=["maxherding","probcover","spectral_direct"])
        for r,methods in refs.items():
            g=w[[m,*methods]].dropna()
            if g.empty:continue
            best=g[methods].max(axis=1)
            rows.append(pd.DataFrame(dict(candidate_accuracy=g[m],reference_accuracy=best,winning_reference=g[methods].idxmax(axis=1),
                                          delta_pp=(g[m]-best).round(6))).reset_index().assign(candidate=m,reference=r))
    paired=pd.concat(rows,ignore_index=True)
    paired.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    summary=paired.groupby(["metric","candidate","reference","condition","draw"]).delta_pp.agg(
        budgets="size",wins=lambda q:q.gt(0).sum(),ties=lambda q:q.eq(0).sum(),mean_pp="mean").reset_index()
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("orders","score"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    acquire() if args.stage=="orders" else score()
