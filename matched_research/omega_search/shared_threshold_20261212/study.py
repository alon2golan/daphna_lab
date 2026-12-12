"""Test a common coverage threshold against opportunity counts."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "provisional_agreement_20261212"
BASE = ROOT.parent / "graph_variance_weight_20261211"
PARENTS = {"threshold_max": "maxherding", "count_max": "maxherding"}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Archived source differs: {path}")


def load(name, digest):
    source = OLD / (name + ".py")
    checked(source, digest)
    spec = importlib.util.spec_from_file_location("archived_" + name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def acquire(bank):
    from threshold import check, share
    check()
    checked(BASE/"order.py", "752b974843b4e208c06fd8486d7a0e489b62f3766a3f4418e53ab2d32917961c")
    checked(BASE/"selector.py", "21a1dfb0995d51b1ef964982d98e0d4d760fa99c6c334218f4320d7d7d367d32")
    h = load("acquire", "0fcd2b0d602febdafde73e68997e6bd3e13727531ca0adea985e18880017ac6b")
    kernel, _, eligible, parent, _, audit = h.raw_inputs(bank)
    from selector import gaussian_batch, positive_edges
    other = ROOT.parent/"npc_region_agreement_20261212"/bank
    fixed = json.loads((other/"geometry.json").read_text())
    assert all(fixed[k] == v for k,v in audit.items())
    checked(other/"neighbors.npy", fixed["neighbors_sha256"])
    near = np.load(other/"neighbors.npy")
    n = len(eligible)
    assert near.shape == (n, 13) and (near != np.arange(n)[:,None]).all()
    audit.update(arms={}, neighbors_sha256=fixed["neighbors_sha256"])
    folder = ROOT/bank/"orders"
    folder.mkdir(parents=True, exist_ok=True)
    ones = np.ones(n)
    start = np.zeros(n)
    first = gaussian_batch(kernel, start, [], ones, 100)
    np.testing.assert_array_equal(first, parent[:100])
    edges = positive_edges(kernel, start)
    print(bank, "positive edges", edges.nnz, flush=True)
    for method in ("unit", *PARENTS):
        hist = list(first)
        covered = start.copy()
        steps = []
        for b in range(100, 1400, 100):
            w = ones if method == "unit" else share(edges, covered, hist, near, method == "count_max")
            batch = gaussian_batch(edges, covered, hist, w, 100)
            hist.extend(batch)
            if method == "unit":
                np.testing.assert_array_equal(batch, parent[b:b+100])
            overlap = int(np.intersect1d(hist, parent[:b+100]).size)
            steps.append(dict(budget=b+100, parent_overlap=overlap,
                              mean_weight=float(w.mean()), zero_weights=int((w==0).sum())))
            print(bank, method, steps[-1], flush=True)
        assert len(hist)==len(set(hist))==1400
        rows = eligible[hist]
        np.savez_compressed(folder/(method+".npz"), local=hist, rows=rows)
        audit["arms"][method]=dict(unit_replay=1400, trace=steps,
            order_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
        (folder.parent/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")


def evaluate(stage, bank, index):
    checked(BASE/"evaluate.py", "9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a")
    driver = load("measure", "c91edaba1ae624235a4e9008f265d4131993537699a8024acbd82f2766e3b6d5")
    driver.ROOT, driver.METHODS = ROOT, tuple(PARENTS)
    evaluator = driver.load_evaluator()
    if stage == "prepare":
        driver.prepare(evaluator, bank)
    else:
        cases = sorted(evaluator.cases(bank), key=lambda c: c not in ("clean","cifar100n"))
        method, case = [(m,c) for c in cases for m in PARENTS][index]
        evaluator.fit(bank, method, case, stage)


def paired_report():
    import pandas as pd
    sys.path.insert(0, str(ROOT.parent))
    from paired_acquisition_scores import compare, summarize, write
    load("report", "2c1e8755af9867a0524a1692a5a2aae260bfd9411bddea40c6c96504b7b1754e").report(ROOT, PARENTS)
    if not (ROOT / "accuracy.csv").exists():
        return
    scores = pd.read_csv(ROOT / "accuracy.csv")
    pairs = compare(scores, pd.read_csv(BASE / "accuracy.csv"), PARENTS,
                    {"threshold_max": ["count_max"]})
    grouped = summarize(pairs)
    write(pairs, ROOT / "paired.csv")
    write(grouped, ROOT / "summary.csv")
    print(grouped.query("candidate=='threshold_max' and regime=='clean' and reference in ['count_max','best_three']").round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("test","order","prepare","screen","full","report"))
    parser.add_argument("bank", nargs="?", choices=("simclr","byol","imagenet50"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "test":
        from threshold import check
        check()
    elif args.stage == "report":
        paired_report()
    elif args.stage == "order":
        acquire(args.bank)
    else:
        evaluate(args.stage,args.bank,args.index)
