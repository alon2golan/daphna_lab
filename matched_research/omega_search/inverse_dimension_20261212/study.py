"""Inverse local intrinsic dimension as a fixed coverage target weight."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "provisional_agreement_20261212"
BASE = ROOT.parent / "graph_variance_weight_20261211"
PARENTS = {"ild_pc": "probcover", "ild_max": "maxherding"}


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


def inverse_dimension(kernel, near):
    """The Gaussian's bandwidth factor cancels in ratios of lengths."""
    k = near.shape[1]
    similarity = kernel[np.arange(len(near))[:, None], near].astype(float)
    repeated = np.flatnonzero((similarity >= 1).any(axis=1))
    for j in repeated:
        row = kernel[j]
        nonzero = row[(row < 1) & (np.arange(len(row)) != j)]
        similarity[j] = np.partition(nonzero, -k)[-k:]
    distance = np.sqrt(-np.log(similarity))
    outer = distance.max(axis=1)
    w = np.log(outer[:, None] / distance).sum(axis=1) / (k - 1)
    assert np.isfinite(w).all() and w.min() >= 0 and w.max() > 0
    return w, len(repeated)


def test_estimator():
    points = np.array([0, 1, 1, 2, 3, 6, 9, 10], dtype=float)
    dist = np.abs(points[:, None] - points[None, :])
    neighbors = np.argsort(dist + 20*np.eye(len(dist)))[:, 1::-1]
    weights, count = inverse_dimension(np.exp(-dist**2), neighbors)
    expected = [np.log(b/a) for a, b in (sorted(d[d > 0])[:2] for d in dist)]
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(inverse_dimension(np.exp(-dist**2/4), neighbors)[0], expected)
    assert count == 2


def pc_order(helpers, balls, ref, weights):
    pc = helpers.load_source("cifar100_probcover_all_20261202/run.py", "checked_probcover",
                             "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
    released, weighted = pc.selectors()
    edges = np.stack(balls.nonzero())
    selected, ones = np.empty(0, dtype=int), np.ones(len(weights))
    for start in range(0, 1400, 100):
        for driver in (None, weighted):
            replay = pc.query(released, driver, edges, ref[:start], ones)
            np.testing.assert_array_equal(replay, ref[start:start+100])
        selected = np.r_[selected, pc.query(released, weighted, edges, selected, weights)]
    return selected


def max_order(kernel, ref, weights):
    from selector import greedy_trajectory
    ones = np.ones(len(weights))
    replay = greedy_trajectory(kernel, lambda history: ones, 1400)
    np.testing.assert_array_equal(replay, ref[:1400])
    return greedy_trajectory(kernel, lambda history: weights, 1400)


def acquire(bank):
    test_estimator()
    checked(BASE/"order.py", "752b974843b4e208c06fd8486d7a0e489b62f3766a3f4418e53ab2d32917961c")
    checked(BASE/"selector.py", "21a1dfb0995d51b1ef964982d98e0d4d760fa99c6c334218f4320d7d7d367d32")
    h = load("acquire", "0fcd2b0d602febdafde73e68997e6bd3e13727531ca0adea985e18880017ac6b")
    kernel, balls, eligible, max_ref, pc_ref, audit = h.raw_inputs(bank)
    w, duplicates = inverse_dimension(kernel, h.neighbors(kernel))
    audit.update(weight_sha256=hashlib.sha256(w.astype("<f8").tobytes()).hexdigest(),
                 rows_with_duplicate=duplicates, quantiles=np.quantile(w,[0,.01,.5,.99,1]).tolist(), arms={})
    print(bank, audit, flush=True)
    directory = ROOT/bank/"orders"
    directory.mkdir(parents=True, exist_ok=True)
    for method, ref in zip(PARENTS, (pc_ref, max_ref)):
        order = pc_order(h, balls, ref, w) if method == "ild_pc" else max_order(kernel, ref, w)
        assert len(order) == len(np.unique(order)) == 1400 and 0 <= order.min() <= order.max() < len(w)
        rows = eligible[order]
        dest = directory/(method+".npz")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, local=order, rows=rows)
        tmp.replace(dest)
        overlap = {b:len(np.intersect1d(ref[:b], order[:b])) for b in (100,400,800,1400)}
        audit["arms"][method] = dict(unit_replay=1400, overlap=overlap,
            order_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
        (directory.parent/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
        print(bank, method, overlap, flush=True)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("test","order","prepare","screen","full","report"))
    parser.add_argument("bank", nargs="?", choices=("simclr","byol","imagenet50"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "test":
        test_estimator()
    elif args.stage == "report":
        load("report","2c1e8755af9867a0524a1692a5a2aae260bfd9411bddea40c6c96504b7b1754e").report(ROOT,PARENTS)
    elif args.stage == "order":
        acquire(args.bank)
    else:
        evaluate(args.stage,args.bank,args.index)
