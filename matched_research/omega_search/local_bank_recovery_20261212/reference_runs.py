"""Full-pool reference trajectories and identical native evaluation on a fresh bank."""
import argparse
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from reference_geometry import ROOT, sha
sys.path.insert(0, str(ROOT.parent / "discovery_mass_20261211"))
from run import config, native, native_score, nearest, selector

CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50", "cifar100n",
    "asym20", "asym30", "asym40", "asym50")
BUDGETS = (100, 400, 800, 1400)
CORE = ("maxherding", "probcover", "uherding")


def atomic_npy(file, values):
    tmp = file.with_suffix(".pending.npy")
    np.save(tmp, np.asarray(values, dtype=np.int64))
    tmp.replace(file)


def draw(case):
    return 0 if case in ("clean", "cifar100n") else 2026121203


def wait(path):
    while not path.exists():
        time.sleep(3)
    return path


class Inputs:
    def __init__(self, bank):
        self.bank = bank
        self.data = Path("/private/tmp/local-bank-recovery-20261212") / bank
        self.out = ROOT / (bank + "_references")
        self.out.mkdir(exist_ok=True)
        self.receipt = json.loads((self.data / "manifest.json").read_text())
        assert sha(self.data / "eligible.npy") == self.receipt["splits"]["eligible"]["sha256"]
        self.raw = np.load(self.data / "eligible.npy")
        self.rows = np.load(self.data / "eligible_rows.npy")
        self.labels = {}
        for case in CONDITIONS:
            stem = f"{case}_{draw(case)}"
            path = self.data / f"observed_{stem}.npy"
            assert sha(path) == self.receipt["annotations"][stem]
            self.labels[case] = np.load(path)[self.rows]

    def order_path(self, method, case):
        suffix = f"_{case}_{draw(case)}" if method == "uherding" else ""
        return self.data / "orders" / (method + suffix + ".npy")


def calibrated_cpu():
    fn = native.evaluate.calibrated_margin
    source_path = inspect.getfile(fn)
    scope = dict(fn.__globals__)
    scope["logits"] = lambda model, feat: native.evaluate.logits(model, feat, device="cpu")
    exec(compile(inspect.getsource(fn).replace('"cuda"', '"cpu"'), source_path, "exec"), scope)
    return scope["calibrated_margin"]


def acquisition(inputs, cases):
    cfg = config()
    student = calibrated_cpu()
    z = native.norm(inputs.raw)
    first = np.load(wait(inputs.order_path("maxherding", "clean")))[:100]
    kernel = np.load(inputs.data / "kernel.npy", mmap_mode="r")
    edges = sparse.load_npz(wait(inputs.data / "unit_positive_edges.npz"))
    for case in cases:
        final = inputs.order_path("uherding", case)
        state = inputs.data / f"uherding_{case}_{draw(case)}.state.npy"
        if final.exists():
            continue
        h = np.load(state) if state.exists() else first.copy()
        np.testing.assert_array_equal(h[:100], first)
        covered = np.zeros(len(inputs.raw))
        for lo in range(0, len(h), 16):
            np.maximum(covered, kernel[h[lo:lo+16]].max(axis=0), out=covered)
        while len(h) < 1400:
            with tempfile.TemporaryDirectory(dir=inputs.data) as temp:
                w, _ = student(inputs.raw, z, h, inputs.labels[case][h], cfg, Path(temp) / "fit")
            assert np.all(np.isfinite(w)) and np.all((w >= 0) & (w <= 1))
            h = np.r_[h, selector.gaussian_batch(edges, covered, h, w, 100)]
            assert len(h) == len(np.unique(h))
            atomic_npy(state, h)
            print(case, "U-Herding labeled", len(h), flush=True)
        atomic_npy(final, h)


def evaluate(inputs, method, cases):
    cfg = config()
    X = native.norm(inputs.raw)
    test = np.load(inputs.data / "test.npy")
    ztest = native.norm(test)
    ytest = np.load(inputs.data / "test_targets.npy")
    val = np.load(inputs.data / "validation.npy")
    vy = np.load(inputs.data / "train_targets.npy")[np.load(inputs.data / "validation_rows.npy")]
    results = inputs.out / "cells"
    results.mkdir(exist_ok=True)
    local = inputs.out / "orders"
    local.mkdir(exist_ok=True)
    while True:
        complete = True
        changed = False
        for case in cases:
            dest = local / f"{case}_{method}.npz"
            if dest.exists():
                continue
            path = inputs.order_path(method, case)
            if not path.exists():
                if method == "uherding":
                    partial = inputs.data / f"uherding_{case}_{draw(case)}.state.npy"
                    if partial.exists():
                        path = partial
                    else:
                        path = inputs.order_path("maxherding", "clean")
                        if not path.exists():
                            complete = False
                            continue
                        order = np.load(path)[:100]
                else:
                    complete = False
                    continue
            if method != "uherding" or path != inputs.order_path("maxherding", "clean"):
                order = np.load(path)
            assert len(order) == len(np.unique(order)) and len(order) % 100 == 0
            assert order.min() >= 0 and order.max() < len(X)
            records = results / f"{method}_{case}.csv"
            frame = pd.read_csv(records) if records.exists() else pd.DataFrame()
            done = {} if frame.empty else {(r.metric,r.budget):r.membership_key for r in frame.itertuples()}
            existing = [] if frame.empty else frame.to_dict("records")
            labels = inputs.labels[case]
            best = np.full(len(ytest), -np.inf)
            winners = np.zeros(len(ytest), int)
            for b in range(100, len(order)+1, 100):
                h = order[:b]
                key = native.study.membership_key(inputs.rows[h], labels[h])
                batch = order[b-100:b]
                sim = X[batch] @ ztest.T
                ix = sim.argmax(0)
                scores = sim[ix, np.arange(len(ytest))]
                improve = scores > best
                winners[improve] = batch[ix[improve]]
                best[improve] = scores[improve]
                for metric in ("one_nn", "mlp"):
                    if metric == "mlp" and b not in BUDGETS:
                        continue
                    if (metric, b) in done:
                        assert done[(metric, b)] == key
                        continue
                    if metric == "mlp":
                        accuracy = native_score(h, labels[h], inputs.raw, val, vy, test, ytest, cfg)
                    else:
                        accuracy = 100*np.mean(labels[winners] == ytest)
                    existing.append(dict(bank=inputs.bank, method=method, condition=case, draw=draw(case), seed=0,
                        budget=b, metric=metric, accuracy=accuracy, test_count=len(ytest),
                        membership_key=key, annotation_sha256=inputs.receipt["annotations"][f"{case}_{draw(case)}"]))
                    tmp = records.with_suffix(".pending.csv")
                    pd.DataFrame(existing).to_csv(tmp, index=False, float_format="%.6f")
                    tmp.replace(records)
                    changed = True
                    if metric == "mlp":print(case, method, b, f"{accuracy:.2f}", flush=True)
            if len(order) < 1400:
                complete = False
            else:
                assert len(existing) == 14 + len(BUDGETS)
                tmp = dest.with_suffix(".pending.npz")
                np.savez(tmp, local=order, rows=inputs.rows[order], known=labels[order])
                tmp.replace(dest)
        if complete:
            return
        time.sleep(2 if changed else 8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", choices=("byol", "barlow"))
    p.add_argument("task", choices=("acquire", *CORE, "pc_calibrated", "typiclust"))
    p.add_argument("conditions", nargs="*", default=list(CONDITIONS))
    args = p.parse_args()
    cases = args.conditions or CONDITIONS
    assert set(cases).issubset(CONDITIONS)
    data = Inputs(args.bank)
    if args.task == "acquire":
        acquisition(data, cases)
    else:
        evaluate(data, args.task, cases)
