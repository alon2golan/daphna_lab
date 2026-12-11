"""Paired test-image uncertainty for complete 1NN curves on the independent pools."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = {
    "local_simclr": Path("/private/tmp/gv-local-simclr-20261211"),
    "portable_full": Path("/private/tmp/gv-full-simclr-20261211"),
    "portable_stl": Path("/private/tmp/graph-weight-stl10"),
}
PARENTS = {"spectral_max": "maxherding", "spectral_pc": "probcover"}
ALIASES = {"gv_maxherding": "spectral_max", "gv_probcover": "spectral_pc"}
ORIGINALS = ["maxherding", "uherding", "probcover"]
BUDGETS = np.arange(100, 1401, 100)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def anchors(x, test, order, stl):
    if stl:
        out = np.empty((len(BUDGETS), len(test)), np.int32)
        for i in range(0, len(test), 256):
            block = test[i:i+256] @ x[order].T
            for k, b in enumerate(BUDGETS):
                out[k, i:i+len(block)] = order[block[:, :b].argmax(axis=1)]
        return out
    ids = np.empty(len(test), np.int32)
    best = np.full(len(test), -np.inf)
    out = []
    for b in BUDGETS:
        batch = order[b-100:b]
        block = x[batch] @ test.T
        arg = block.argmax(axis=0)
        val = block[arg, np.arange(len(ids))]
        improve = val > best
        ids[improve] = batch[arg[improve]]
        best[improve] = val[improve]
        out.append(ids.copy())
    return np.stack(out)


def stratified(effects, truth, n=3000, seed=20261211):
    rng = np.random.default_rng(seed)
    estimates = np.zeros((n, effects.shape[1]))
    for label in np.unique(truth):
        group = effects[truth == label]
        prob = np.full(len(group), 1/len(group))
        for lo in range(0, n, 100):
            size = min(100, n-lo)
            frequency = rng.multinomial(len(group), prob, size=size)
            estimates[lo:lo+size] += frequency @ group
    return np.quantile(estimates / len(truth), [.025,.975], axis=0)


def run(bank):
    folder, cache = ROOT / bank, CACHE[bank]
    stl = bank == "portable_stl"
    source = cache / "inputs" if stl else cache
    files = ["accuracy.csv", "u_nearest.csv"] if stl else ["nearest.csv"]
    frame = pd.concat([pd.read_csv(folder/f) for f in files if (folder/f).exists()])
    frame = frame[frame.metric.eq("one_nn")].copy()
    frame["method"] = frame.method.replace(ALIASES)
    raw, test = [normalize(np.load(source/file)) for file in
                 (("train_features.npy","test_features.npy") if stl else ("eligible.npy","test.npy"))]
    truth = np.load(source / "test_targets.npy")
    subset = None if stl else np.load(source / "eligible_rows.npy")
    assert frame.seed.eq(0).all() and frame.test_count.eq(len(truth)).all()
    assert not frame.duplicated(["method","condition","draw","budget"]).any()
    matrices = {}
    blocks = {}
    wanted = list(PARENTS) + ORIGINALS
    for (condition, draw), rows in frame.groupby(["condition","draw"]):
        if not all(len(rows[rows.method.eq(m)]) == len(BUDGETS) for m in wanted):
            continue
        if stl:
            key = "clean" if condition=="clean" else f"{condition}_draw{draw}"
            label_file = source / (("train_targets" if key=="clean" else key) + ".npy")
        else:
            key = f"{condition}_{draw}"
            label_file = source / f"observed_{key}.npy"
        assert set(rows.annotation_sha256) == {file_sha(label_file)}
        known = np.load(label_file)
        if subset is not None:
            known = known[subset]
        correct = {}
        for method in wanted:
            name = {v:k for k,v in ALIASES.items()}.get(method,method) if not stl else method
            order_id = f"uherding_{key}" if method=="uherding" else name
            if order_id not in matrices:
                order = np.load(cache/"orders"/(order_id+".npy"))
                assert len(np.unique(order))==len(order)==BUDGETS[-1]
                matrices[order_id] = anchors(raw, test, order, stl)
            correct[method] = (known[matrices[order_id]] == truth[None,:]).astype(np.int8)
            published = rows[rows.method.eq(method)].sort_values("budget")
            np.testing.assert_array_equal(published.budget,BUDGETS)
            np.testing.assert_allclose(100*correct[method].mean(axis=1),published.accuracy,atol=1e-6,rtol=0)
        ref_stack = np.stack([correct[m] for m in ORIGINALS])
        best = ref_stack[ref_stack.sum(axis=2).argmax(axis=0), np.arange(len(BUDGETS))]
        for candidate, parent in PARENTS.items():
            for ref, baseline in ((parent,correct[parent]),("core_max_u_pc",best)):
                deltas = correct[candidate] - baseline
                blocks[candidate,ref,condition,int(draw)] = (deltas.mean(axis=0),int((deltas.sum(axis=1)>0).sum()))
    draw_count = 2 if bank in ("local_simclr","portable_stl") else 1
    scopes = [("clean",["clean"],1)]
    if not stl:
        scopes.append(("cifar100n",["cifar100n"],1))
    scopes.extend((prefix+"20–50",[prefix+str(k) for k in (20,30,40,50)],4*draw_count)
                  for prefix in (("sym",) if stl else ("sym","asym")))
    effects, records = [], []
    for candidate,parent in PARENTS.items():
        for ref in (parent,"core_max_u_pc"):
            for scope,cases,expected in scopes:
                measured = [v for (m,r,c,_),v in blocks.items() if (m,r)==(candidate,ref) and c in cases]
                if len(measured) != expected:
                    continue
                values = 100*np.mean([v for v,_ in measured],axis=0)
                effects.append(values)
                records.append(dict(bank=bank,metric="one_nn",candidate=candidate,reference=ref,
                                    regime=scope,cells=expected*len(BUDGETS),wins=sum(w for _,w in measured),
                                    mean_pp=values.mean(),test_count=len(truth),replicates=3000))
    if not records:
        return
    intervals = stratified(np.stack(effects,axis=1),truth)
    out = pd.DataFrame(records).assign(lo95_pp=intervals[0],hi95_pp=intervals[1])
    temp = folder/"intervals.pending"
    out.to_csv(temp,index=False,float_format="%.6f")
    temp.replace(folder/"intervals.csv")
    print(out.to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",choices=CACHE)
    run(parser.parse_args().bank)
