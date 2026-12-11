"""Read completed native checkpoints with their exact labeled rows and annotations."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/cs/labs/daphna/tomn/projects")
CAMPAIGN = PROJECT / "covherding_balanced_coverage_20261211"
FIELDS = "bank condition method budget seed annotation_sha256 membership_key mlp one_nn".split()
ARMS = ("pc_calibrated", "pc_balanced_coverage", "gaussian_balanced_coverage")
BUDGETS = (100,400,800,1400)


def membership(rows, labels):
    h = hashlib.sha256()
    for part in (rows, labels):
        arr = np.ascontiguousarray(part, dtype=np.int64)
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def snapshot(bank):
    root = CAMPAIGN / bank
    fit = root / "evaluation"
    if not (fit / "trajectories").is_dir():
        return
    eligible = np.load(fit / "inputs/eligible.npy")
    np.testing.assert_array_equal(eligible, np.load(root / "eligible.npy"))
    if bank == "imagenet50":
        hashes = json.loads((fit / "inputs/annotation_hashes.json").read_text())
        labels = {c:(fit / f"inputs/{c}.npy", h) for c,h in hashes.items()}
    else:
        archive = (PROJECT / "cifar100_uncertain_uncovered_20261203" if bank == "byol"
                   else PROJECT / "cifar100_covsplit_20261208" / bank)
        plan = json.loads((archive / "plan.json").read_text())
        assert plan["seed"] == 0
        labels = {c:(Path(m["observed_path"]), m["observed_sha256"]) for c,m in plan["noises"].items()}
    for c, (label_file, label_sha) in labels.items():
        scores = [(m, fit / "trajectories" / f"{c}_{m}/accuracy.csv") for m in ARMS]
        scores = [(m, path) for m,path in scores if path.is_file()]
        if not scores:
            continue
        assert hashlib.sha256(label_file.read_bytes()).hexdigest() == label_sha
        observed = np.load(label_file)
        for method, path in scores:
            with np.load(root / "orders" / f"{method}.npz") as order:
                ids = order["rows"]
                np.testing.assert_array_equal(eligible[order["local"]], ids)
                assert len(np.unique(ids)) == len(ids) == 1400
            with path.open() as f:
                group = list(csv.DictReader(f))
            budgets = [int(r["budget"]) for r in group]
            assert budgets == list(BUDGETS[:len(group)])
            for b,r in zip(budgets,group):
                assert (r["condition"],r["method"],r["seed"],r["annotation_sha256"]) == (c,method,"0",label_sha)
                assert int(r["test_count"]) == (2500 if bank=="imagenet50" else 10000)
                assert membership(ids[:b],observed[ids[:b]]) == r["membership_key"]
                assert all(0 <= float(r[k]) <= 100 for k in ("mlp","one_nn"))
                yield {**r,"bank":bank}


if __name__ == "__main__":
    out = csv.DictWriter(sys.stdout, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    out.writeheader()
    for bank in ("byol","simclr","imagenet50"):
        out.writerows(snapshot(bank))
