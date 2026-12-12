"""Shared annotations, readout policies, original test sets and pointwise controls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from orders import ROOT, PREVIOUS, FULL, STL, DATA, STL_DATA, BUDGETS, sha, unit

CENTER = [100, 400, 800, 1400]
KEY = ["condition", "draw", "seed", "budget", "metric", "annotation_sha256", "test_count"]
METHODS = ("maxherding", "probcover")
CORE = ("maxherding", "uherding", "probcover")


def membership(rows, y):
    digest = hashlib.sha256()
    for each in (rows, y):
        v = np.ascontiguousarray(each, dtype=np.int64)
        digest.update(str(v.shape).encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


def data(bank):
    if bank == "cifar":
        # The original human clean vector and feature-bank clean vector cover all
        # 50,000 rows. Compare them before applying the eligible IDs to any labels.
        meta = json.loads((FULL / "manifest.json").read_text())
        human = Path("/private/tmp/gv-local-simclr-20261211/human")
        clean = np.load(DATA / "train_targets.npy")
        np.testing.assert_array_equal(clean, np.load(human / "clean.npy"))
        np.testing.assert_array_equal(np.load(human / "human.npy"), np.load(DATA / "observed_cifar100n_0.npy"))
        human_hash = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
        assert sha(human / "human.npy") == meta["labels"]["cifar100n_0"] == human_hash
        for nm in ("train_targets", "eligible_rows", "eligible", "validation_rows", "test", "test_targets"):
            assert sha(DATA / (nm + ".npy")) == meta["files"][nm], nm
        ids = np.load(DATA / "eligible_rows.npy")
        assert len(clean) == 50000 and len(ids) == 45000
        x, test, truth = [np.load(DATA / (k + ".npy")) for k in ["eligible", "test", "test_targets"]]
        cases = {}
        for key, digest in meta["labels"].items():
            case, draw = key.rsplit("_", 1)
            path = DATA / f"observed_{key}.npy"
            assert sha(path) == digest
            cases[case, int(draw)] = np.load(path)[ids], digest
        return ids, x, test, truth, cases
    cache = STL_DATA / "inputs"
    audits = json.loads((STL / "bank_audit.json").read_text())
    meta = json.loads((PREVIOUS.parent / "prototype_stl10_20261211/manifest.json").read_text())
    for name, digest in audits["feature_hashes"].items():
        assert sha(cache / (name + ".npy")) == digest
    assert sha(cache / "test_targets.npy") == meta["files"]["test_targets"]
    x, test, truth = [np.load(cache / (k + ".npy")) for k in ["train_features", "test_features", "test_targets"]]
    cases = {}
    for case in ("clean", *[f"sym{rate}_draw{draw}" for draw in (21,22) for rate in (20,30,40,50)]):
        name = "train_targets" if case == "clean" else case
        path = cache / (name + ".npy")
        digest = meta["files"][name]
        assert sha(path) == digest
        kind, draw = (case, -1) if case == "clean" else (case.split("_")[0], int(case.split("draw")[1]))
        cases[kind, draw] = np.load(path), digest
    return np.arange(len(x)), x, test, truth, cases


def original_checks(bank):
    parts = ([FULL / "nearest.csv", FULL / "native.csv"] if bank == "cifar" else
             [STL / x for x in ("accuracy.csv", "native.csv", "u_native.csv", "u_nearest.csv")])
    base = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
    base = base[base.method.isin(CORE)]
    assert not base.duplicated(KEY + ["method"]).any()
    return base


def checked_history(bank, parent):
    folder = ROOT / bank
    info = json.loads((folder / "geometry.json").read_text())[parent]
    path = folder / (parent + ".npy")
    source = (DATA if bank == "cifar" else STL_DATA) / "orders" / (parent + ".npy")
    if info["unit_replay"] != 1400 or sha(path) != info["candidate_sha256"] or sha(source) != info["reference_sha256"]:
        raise ValueError(f"Order or identity replay mismatch for {bank}, {parent}")
    return np.load(path)


def nearest_order(bank, x, test, order):
    if bank == "stl":
        sys.path.insert(0, str(STL))
        from run import nearest_predictions
        return nearest_predictions(x, test, order)
    best = np.full(len(test), -np.inf)
    ids = np.zeros(len(test), dtype=int)
    result = {}
    for start in range(0, len(order), 100):
        batch = order[start:start+100]
        sim = x[batch] @ test.T
        closest = sim.argmax(axis=0)
        s = sim[closest, np.arange(len(test))]
        keep = s > best
        ids[keep], best[keep] = batch[closest[keep]], s[keep]
        result[start+100] = ids.copy()
    return result


def save(path, frame):
    tmp = path.with_suffix(".pending")
    frame.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)


def nearest_checks(bank):
    out = ROOT / bank
    rows, raw, raw_test, truth, cases = data(bank)
    x, test = unit(raw), unit(raw_test)
    orig = original_checks(bank)
    original = orig[orig.metric.eq("one_nn")].set_index(KEY + ["method"])
    baseline = DATA if bank == "cifar" else STL_DATA
    records = []
    for parent in METHODS:
        for name, path in [(parent, baseline / "orders" / (parent + ".npy")),
                           ("relative_" + parent, out / (parent + ".npy"))]:
            hist = np.load(path) if name == parent else checked_history(bank, parent)
            near = nearest_order(bank, x, test, hist)
            for b in BUDGETS:
                for (case, draw), (y, digest) in cases.items():
                    value = 100 * np.mean(y[near[b]] == truth)
                    if name == parent:
                        key = (case, draw, 0, b, "one_nn", digest, len(test), parent)
                        np.testing.assert_allclose(value, original.loc[key].accuracy, atol=1e-6, rtol=0)
                    else:
                        records.append(dict(method=name, condition=case, draw=draw, seed=0, budget=b,
                                            metric="one_nn", annotation_sha256=digest, test_count=len(test),
                                            membership_key=membership(rows[hist[:b]], y[hist[:b]]), accuracy=value))
    save(out / "nearest.csv", pd.DataFrame(records))
    print(bank, len(records), "new 1NN scores, both unchanged parents replayed", flush=True)


def build_fitter(bank, x, test, truth):
    if bank == "cifar":
        sys.path.insert(0, str(ROOT.parent / "discovery_mass_20261211"))
        import run as discovery
        cfg = discovery.config()
        val = np.load(DATA / "validation.npy")
        global_train = np.load(DATA / "train.npy", mmap_mode="r")
        validation_rows = np.load(DATA / "validation_rows.npy")
        np.testing.assert_array_equal(val, global_train[validation_rows])
        vy = np.load(DATA / "train_targets.npy")[validation_rows]
        return lambda chosen, known: discovery.native_score(chosen, known, x, val, vy, test, truth, cfg)
    sys.path.insert(0, str(STL))
    import native
    # Only temporary checkpoints go here. The original data and receipts are read-only.
    native.CACHE = Path(tempfile.gettempdir()) / "relative-density-stl-fits-20261212"
    native.CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ztest = unit(test)
    config = native.config()
    return lambda chosen, known: native.train_one(chosen, known, x, test, ztest, truth, config)["accuracy"]


def native_checks(bank, methods):
    out = ROOT / bank
    rowids, x, test, truth, cases = data(bank)
    fitter = build_fitter(bank, x, test, truth)
    base = original_checks(bank)
    base = base[base.metric.eq("mlp")].set_index(KEY + ["method"])
    baseline = DATA if bank == "cifar" else STL_DATA
    clean, draw = next(k for k in cases if k[0] == "clean")
    y, h = cases[clean, draw]
    first = np.load(baseline / "orders/maxherding.npy")[:100]
    control = base.loc[(clean, draw, 0, 100, "mlp", h, len(test), "maxherding")]
    key = membership(rowids[first], y[first])
    assert key == control["membership_key" if bank == "cifar" else "membership_sha256"]
    replay = fitter(first, y[first])
    np.testing.assert_allclose(replay, control.accuracy, rtol=0, atol=1e-6)
    (out / "mlp_replay.json").write_text(json.dumps(dict(budget=100, seed=0, condition="clean",
        membership_key=key, candidate_code_replay=replay, reference=float(control.accuracy)), indent=2) + "\n")
    path = out / "native.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["method"], r["condition"], r["draw"], r["budget"]): r for r in records}
    histories = {parent: checked_history(bank, parent) for parent in methods}
    for (case, draw), (y, digest) in cases.items():
        for b in CENTER:
            for parent in methods:
                name = "relative_" + parent
                chosen = histories[parent][:b]
                known = y[chosen]
                membership_key = membership(rowids[chosen], known)
                previous = done.get((name, case, draw, b))
                if previous:
                    assert previous["annotation_sha256"] == digest and previous["membership_key"] == membership_key
                    assert previous["seed"] == 0 and previous["metric"] == "mlp" and previous["test_count"] == len(truth)
                    continue
                value = fitter(chosen, known)
                records.append(dict(method=name, condition=case, draw=draw, seed=0, budget=b, metric="mlp",
                                    annotation_sha256=digest, test_count=len(test),
                                    membership_key=membership_key, accuracy=value))
                save(path, pd.DataFrame(records))
            print(bank, case, draw, b, "native complete", flush=True)


def report(bank):
    out = ROOT / bank
    ref = original_checks(bank).pivot(index=KEY, columns="method", values="accuracy")
    pieces = [pd.read_csv(out / f) for f in ("nearest.csv","native.csv") if (out / f).exists()]
    if not pieces:
        return
    scores = pd.concat(pieces)
    pairs = []
    for parent in METHODS:
        candidate = scores[scores.method.eq("relative_" + parent)].set_index(KEY)
        if candidate.empty:
            continue
        aligned = ref.loc[candidate.index, list(CORE)]
        if aligned.isna().any().any() or not aligned.index.is_unique:
            raise ValueError("Missing aligned original controls")
        for name, controls in [(c, [c]) for c in CORE] + [("strongest_three", list(CORE))]:
            best = aligned[controls].max(axis=1)
            pairs.append(pd.DataFrame(dict(candidate_accuracy=candidate.accuracy, reference_accuracy=best,
                                           winning_reference=aligned[controls].idxmax(axis=1),
                                           delta_pp=(candidate.accuracy - best).round(6))).reset_index()
                         .assign(candidate="relative_" + parent, reference=name))
    combined = pd.concat(pairs)
    summary = combined.groupby(["condition", "draw", "metric", "candidate", "reference"]).delta_pp.agg(
        budgets="size", wins=lambda x: (x > 0).sum(), ties=lambda x: (x == 0).sum(), mean_pp="mean").reset_index()
    summary["complete"] = summary.budgets.eq(summary.metric.map({"mlp": 4, "one_nn": 14}))
    summary["native_pass"] = summary.complete & summary.metric.eq("mlp") & summary.wins.ge(3) & summary.mean_pp.ge(.5)
    save(out / "paired.csv", combined)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("bank", choices=["cifar", "stl"])
    cli.add_argument("stage", choices=["nearest", "native", "report"])
    cli.add_argument("--method", choices=METHODS, help="Score an already finished order first.")
    opt = cli.parse_args()
    if opt.stage == "nearest":
        nearest_checks(opt.bank)
    elif opt.stage == "native":
        native_checks(opt.bank, [opt.method] if opt.method else METHODS)
    report(opt.bank)
