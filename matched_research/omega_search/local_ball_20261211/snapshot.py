"""Read only finished candidate metrics from the running Phoenix jobs."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path("/cs/labs/daphna/tomn/projects")
FIELDS = "bank condition method budget seed membership_key annotation_sha256 mlp one_nn".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def membership(rows, labels):
    h = hashlib.sha256()
    for values in (rows, labels):
        v = np.ascontiguousarray(values, dtype=np.int64)
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def read(bank, method):
    curve = method.startswith("radius_outer_bootstrap_")
    imagenet = bank == "imagenet50"
    if bank == "byol":
        campaign = "uncertainty_curve" if curve else method
        root = PROJECT/f"covherding_{campaign}_20261211/byol"
    elif imagenet:
        root = PROJECT/f"imagenet50_{method}_20261211"
    else:
        root = PROJECT/f"cifar100_{method}_20261211/transfer"/bank
    if not (root/"trajectories").is_dir():
        return
    if imagenet:
        inputs = PROJECT/"imagenet50_covsplit_20261208/inputs"
        hashes = json.loads((inputs/"annotation_hashes.json").read_text())
        noises = {c:(inputs/(c+".npy"), h) for c,h in hashes.items()}
        seed = 0
    else:
        inputs = root/"inputs"
        plan = json.loads((root/"plan.json").read_text())
        seed = plan["seed"]
        noises = {c:(Path(v["observed_path"]),v["observed_sha256"]) for c,v in plan["noises"].items()}
    eligible = np.load(inputs/"eligible.npy")
    for c,(path,sha) in noises.items():
        folder = root/"trajectories"/(c+"_"+method)
        if not folder.exists():
            continue
        if bank == "byol":
            order = root/"orders"/f"{c}_{method}.npz" if curve else root/"order.npz"
        elif imagenet or curve:
            order = root/"orders"/c/(method+".npz")
        else:
            order = root/"orders/geometry"/(method+".npz")
        with np.load(order) as chosen:
            rows = chosen["rows"]
            np.testing.assert_array_equal(rows, eligible[chosen["local"]])
            assert rows.shape == (1400,) and len(np.unique(rows)) == 1400
        assert digest(path) == sha
        y = np.load(path)[rows]
        if bank == "byol":
            scores = []
            for f in sorted(folder.glob("budget_*/metrics.json")):
                r = json.loads(f.read_text())
                assert r["full_test_count"] == 10000 and r["method"] == method and r["condition"] == c
                scores.append(dict(budget=r["annotation_budget"], membership_key=r["membership_key"],
                              mlp=r["classifier_accuracy_percent"], one_nn=r["accuracy_1nn_percent"]))
        else:
            accuracy = folder/"accuracy.csv"
            if not accuracy.exists():
                continue
            with accuracy.open() as f:
                scores = list(csv.DictReader(f))
            assert all((r["condition"],r["method"],r["annotation_sha256"],int(r["seed"])) ==
                       (c,method,sha,seed) for r in scores)
        seen = set()
        for r in scores:
            b = int(r["budget"])
            assert b in range(100,1401,100) and b not in seen
            seen.add(b)
            assert r["membership_key"] == membership(rows[:b], y[:b])
            assert all(0 <= float(r[field]) <= 100 for field in ("mlp","one_nn"))
            yield dict(bank=bank, condition=c, method=method, budget=b, seed=seed,
                       annotation_sha256=sha, membership_key=r["membership_key"], mlp=r["mlp"], one_nn=r["one_nn"])


if __name__ == "__main__":
    w = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    for bank in ("byol", "simclr", "imagenet50", "barlow", "moco"):
        for method in ("local_ball", "density_vote", "radius_outer_bootstrap_exp", "radius_outer_bootstrap_log"):
            w.writerows(read(bank, method))
