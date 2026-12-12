"""Run identical native and nearest-neighbor evaluators on each independent order."""
import csv
import json
import sys
import time

import numpy as np
import pandas as pd

from orders import CASES, METHODS, DATA, FULL, ROOT, checked_inputs

sys.path.insert(0, str(ROOT.parent / "discovery_mass_20261211"))
from run import native_score, config, native, nearest

FOUR = (100, 400, 800, 1400)
CORE = ("maxherding", "uherding", "probcover")
KEY = ["condition", "draw", "seed", "budget", "metric", "annotation_sha256", "test_count"]


def export(rows, name):
    dest = ROOT / name
    temp = dest.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(temp, index=False, float_format="%.6f")
    temp.replace(dest)


def original(rows, cases):
    native_ref = pd.read_csv(FULL / "native.csv")
    native_ref = native_ref[native_ref.method.isin(CORE)]
    assert len(native_ref) == len(CASES) * len(FOUR) * len(CORE)
    for (m, case), group in native_ref.groupby(["method", "condition"]):
        draw, digest, labels = cases[case]
        assert group.annotation_sha256.eq(digest).all() and group.draw.eq(draw).all()
        name = f"uherding_{case}_{draw}" if m == "uherding" else m
        indices = np.load(DATA / "orders" / f"{name}.npy")
        for r in group.itertuples():
            chosen = indices[:r.budget]
            assert native.study.membership_key(rows[chosen], labels[chosen]) == r.membership_key
    nn_ref = pd.read_csv(FULL / "nearest.csv")
    nn_ref = nn_ref[nn_ref.method.isin(CORE)]
    assert len(nn_ref) == len(CASES) * 14 * len(CORE)
    return pd.concat([native_ref, nn_ref], ignore_index=True)


def report(candidate, reference):
    scores = pd.concat([reference, pd.DataFrame(candidate)], ignore_index=True)
    assert not scores.duplicated(KEY + ["method"]).any()
    pivot = scores.pivot(index=KEY, columns="method", values="accuracy")
    deltas = []
    for method in METHODS:
        if method not in pivot:
            continue
        sets = {r: [r] for r in CORE}
        sets["best_three"] = list(CORE)
        if method == "jackknife":
            sets["prototype_margin"] = ["prototype_margin"]
        for name, refs in sets.items():
            if not set(refs).issubset(pivot.columns):
                continue
            block = pivot[[method, *refs]].dropna()
            best = block[refs].max(axis=1)
            if len(best):
                deltas.append(pd.DataFrame(dict(candidate_accuracy=block[method], reference_accuracy=best,
                    reference=name, winning_reference=block[refs].idxmax(axis=1), method=method,
                    delta_pp=(block[method]-best).round(6))).reset_index())
    if not deltas:
        return
    pairs = pd.concat(deltas, ignore_index=True)
    export(pairs, "paired.csv")
    summary = pairs.groupby(["condition", "draw", "method", "reference", "metric"]).delta_pp.agg(
        budgets="size", wins=lambda x: (x > 0).sum(), ties=lambda x: (x == 0).sum(), mean_pp="mean").reset_index()
    summary["expected"] = summary.metric.map({"mlp":4, "one_nn":14})
    export(summary, "summary.csv")


def run():
    rows, cases = checked_inputs()
    refs = original(rows, cases)
    x, test = (np.load(DATA / f"{s}.npy") for s in ("eligible", "test"))
    truth = np.load(DATA / "test_targets.npy")
    validation = np.load(DATA / "validation.npy")
    vy = np.load(DATA / "train_targets.npy")[np.load(DATA / "validation_rows.npy")]
    np.testing.assert_array_equal(validation, np.load(DATA / "train.npy", mmap_mode="r")[np.load(DATA / "validation_rows.npy")])
    cfg = config()
    test_unit, x_unit = nearest.norm(test), nearest.norm(x)
    path = ROOT / "accuracy.csv"
    records = pd.read_csv(path).to_dict("records") if path.is_file() else []
    done = {(r["condition"], r["method"], r["metric"], int(r["budget"])): r for r in records}
    replay = ROOT / "mlp_replay.json"
    if not replay.exists():
        first = np.load(DATA / "orders/maxherding.npy")[:100]
        y = cases["clean"][2][first]
        measured = native_score(first, y, x, validation, vy, test, truth, cfg)
        original_score = refs.query("condition=='clean' and metric=='mlp' and method=='maxherding' and budget==100").iloc[0]
        np.testing.assert_allclose(measured, original_score.accuracy, rtol=0, atol=1e-6)
        replay.write_text(json.dumps({"clean_100_accuracy": measured, "reference": original_score.accuracy,
                                       "membership_key": original_score.membership_key}, indent=2)+"\n")
    cache = dict(zip(refs.loc[refs.metric.eq("mlp"), "membership_key"], refs.loc[refs.metric.eq("mlp"), "accuracy"]))
    cache.update({r["membership_key"]:r["accuracy"] for r in records if r["metric"] == "mlp"})
    expected = len(CASES) * len(METHODS) * (14 + 4)
    while len(done) < expected:
        changed = False
        for case in CASES:
            draw, digest, observed = cases[case]
            for method in METHODS:
                order_path = ROOT / "orders" / f"{case}_{method}.npz"
                if not order_path.is_file():
                    continue
                with np.load(order_path) as saved:
                    order = saved["local"]
                    np.testing.assert_array_equal(saved["rows"], rows[order])
                    np.testing.assert_array_equal(saved["known"], observed[order])
                need_nn = (case, method, "one_nn", len(order)) not in done
                best = np.full(len(truth), -np.inf)
                winners = np.zeros(len(truth), int)
                for b in range(100, len(order) + 1, 100):
                    selected = order[:b]
                    membership = native.study.membership_key(rows[selected], observed[selected])
                    if need_nn:
                        batch = order[b-100:b]
                        sim = x_unit[batch] @ test_unit.T
                        ix = sim.argmax(0)
                        score = sim[ix, np.arange(len(truth))]
                        update = score > best
                        best[update] = score[update]
                        winners[update] = batch[ix[update]]
                    for metric in ("one_nn", "mlp"):
                        key = (case, method, metric, b)
                        if metric == "mlp" and b not in FOUR:
                            continue
                        if key in done:
                            assert done[key]["membership_key"] == membership
                            continue
                        if metric == "one_nn":
                            assert need_nn
                            value = 100 * np.mean(observed[winners] == truth)
                            if b == 100:
                                base = refs[(refs.condition==case)&(refs.metric==metric)&(refs.budget==b)&(refs.method=="maxherding")]
                                np.testing.assert_allclose(value, base.accuracy.iat[0], atol=1e-6, rtol=0)
                        else:
                            if membership not in cache:
                                cache[membership] = native_score(selected, observed[selected], x, validation, vy, test, truth, cfg)
                            value = cache[membership]
                        record = dict(condition=case, draw=draw, seed=0, budget=b, metric=metric, annotation_sha256=digest,
                                      test_count=len(truth), method=method, membership_key=membership, accuracy=value)
                        done[key] = record
                        records.append(record)
                        export(records, "accuracy.csv")
                        changed = True
                        if metric == "mlp":
                            print(case, method, b, value, flush=True)
                if changed:
                    report(records, refs)
        if not changed and len(done)<expected:
            time.sleep(4)
    report(records, refs)
    print("Verified", len(done), "candidate evaluation cells", flush=True)


if __name__ == "__main__":
    run()
