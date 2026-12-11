"""Retrospective label-mix check on frozen seed-zero orders. No acquisition or training."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/cs/labs/daphna/tomn/projects/cifar100_covsplit_20261208/barlow")
ARMS = ("inner_bootstrap_support", "outer_bootstrap_support", "probcover", "maxherding", "uherding")


def digest(rows, labels):
    h = hashlib.sha256()
    for arr in (rows, labels):
        arr = np.ascontiguousarray(arr, dtype=np.int64)
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def readout():
    plan = json.loads((ROOT / "plan.json").read_text())
    provenance = json.loads((ROOT / "inputs/provenance.json").read_text())
    eligible = np.load(ROOT / "inputs/eligible.npy")
    clean = np.load(provenance["files"]["train.labels"])
    assert plan["seed"] == 0
    for c in ("sym20","sym30","sym40","sym50"):
        noise = plan["noises"][c]
        path = Path(noise["observed_path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == noise["observed_sha256"]
        observed = np.load(path)
        for m in ARMS:
            folder = "geometry" if m in ("maxherding","probcover") else c
            with np.load(ROOT / "orders" / folder / f"{m}.npz") as hist:
                ids = hist["rows"][:1400]
                np.testing.assert_array_equal(ids, eligible[hist["local"][:1400]])
                if folder != "geometry":
                    np.testing.assert_array_equal(observed[ids], hist["known"][:1400])
            assert len(np.unique(ids)) == 1400
            for b in range(100, 1401, 100):
                rows = ids[:b]
                good = clean[rows] == observed[rows]
                yield (c,m,b,int((~good).sum()),len(np.unique(clean[rows])),
                       len(np.unique(clean[rows[good]])),noise["observed_sha256"],digest(rows,observed[rows]))


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["condition","method","budget","incorrect_labels","true_classes",
                  "correctly_labeled_classes","annotation_sha256","membership_key"])
    out.writerows(readout())
