"""Paired test-image uncertainty for completed SimCLR native MLP curves."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PROJECT = Path("/cs/labs/daphna/tomn/projects")
ARCHIVE = PROJECT / "cifar100_covsplit_20261208/simclr"
REFS = ("maxherding", "uherding", "probcover")
BASE = "radius_outer_bootstrap"
SHAPES = (BASE, BASE+"_exp", BASE+"_log")
CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50")
BUDGETS = tuple(range(100, 1401, 100))


def pack():
    prov = json.loads((ARCHIVE / "inputs/provenance.json").read_text())
    plan = json.loads((ARCHIVE / "plan.json").read_text())
    arrays = []
    for key in ("test.labels", "test.sample_ids"):
        file = Path(prov["files"][key])
        assert hashlib.sha256(file.read_bytes()).hexdigest() == prov["sha256"][key]
        arrays.append(np.load(file))
    truth, ids = arrays
    np.testing.assert_array_equal(np.unique(truth, return_counts=True)[1], np.full(100, 100))
    assert len(np.unique(ids)) == len(truth) == 10000
    payload = {"truth": truth}
    for cond in CONDITIONS:
        for method in REFS + SHAPES:
            root = ARCHIVE if method in (*REFS, BASE) else PROJECT / f"cifar100_{method}_20261211/transfer/simclr"
            folder = root / "trajectories" / f"{cond}_{method}"
            score = folder / "accuracy.csv"
            if not score.is_file():
                continue
            with score.open() as f:
                rows = {int(r["budget"]): r for r in csv.DictReader(f)}
            if not set(BUDGETS).issubset(rows):
                continue
            correct = []
            for budget in BUDGETS:
                row = rows[budget]
                assert (row["condition"], row["method"], row["seed"]) == (cond, method, "0")
                assert row["annotation_sha256"] == plan["noises"][cond]["observed_sha256"]
                meta = json.loads((folder / f"budget_{budget:04d}/metrics.json").read_text())
                assert meta["annotation_budget"] == budget and meta["full_test_count"] == len(truth)
                assert meta["membership_key"] == row["membership_key"]
                model = Path(meta["classifier_checkpoint"]).parent
                np.testing.assert_array_equal(np.load(model / "test_sample_ids.npy"), ids)
                pred = np.load(model / "test_predictions.npy")
                assert pred.shape == truth.shape
                hits = pred == truth
                np.testing.assert_allclose(100*hits.mean(), float(row["mlp"]), rtol=0, atol=1e-6)
                correct.append(np.packbits(hits))
            payload[cond+"__"+method] = np.stack(correct)
    return payload


def intervals():
    payload = pack()
    truth = payload["truth"]
    grouped = np.argsort(truth, kind="stable")
    output = []
    for cond in CONDITIONS:
        active = [m for m in SHAPES if cond+"__"+m in payload]
        if not active:
            continue
        methods = list(REFS) + active
        hits = np.stack([np.unpackbits(payload[cond+"__"+m], axis=-1)[:, grouped] for m in methods])
        observed = hits.mean(axis=2)*100
        obs_gap = observed[len(REFS):] - observed[:len(REFS)].max(axis=0)
        all_present = len(active) == len(SHAPES)
        rng = np.random.default_rng(20261211)
        flat = hits.reshape(-1, len(truth)).astype(np.float32).T.copy()
        runs = []
        for _ in range(32):
            # Resample 100 test images per true class, identically across arms and budgets.
            counts = rng.multinomial(100, np.full(100, .01), size=(64,100))
            acc = (counts.reshape(64,-1).astype(np.float32) @ flat).reshape(64,len(methods),len(BUDGETS))
            gap = (acc[:,len(REFS):] - acc[:,:len(REFS)].max(axis=1,keepdims=True)) *.01
            if all_present:
                gap = np.concatenate([gap, gap.min(axis=1, keepdims=True)], axis=1)
            runs.append(gap.mean(axis=2))
        if all_present:
            active.append("all_three")
            obs_gap = np.vstack([obs_gap, obs_gap.min(axis=0)])
        lo, hi = np.quantile(np.vstack(runs), [.025, .975], axis=0)
        for m, curve, lower, upper in zip(active, obs_gap, lo, hi):
            output.append(dict(condition=cond, method=m, budgets=len(curve), wins=int((curve.round(6)>0).sum()),
                               mean_pp=round(curve.mean(),4), test_lower_pp=round(lower,4),
                               test_upper_pp=round(upper,4), replicates=2048))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
    intervals()
