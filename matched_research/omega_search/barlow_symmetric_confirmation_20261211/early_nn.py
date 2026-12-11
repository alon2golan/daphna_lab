"""Secondary 1NN and realized noise on frozen original and fresh Barlow histories."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from curve_readout import BUDGETS, nearest_counts

PROJECT = Path("/cs/labs/daphna/tomn/projects")
ARCHIVE = PROJECT / "cifar100_covsplit_20261208/barlow"
STUDY = PROJECT / "cifar100_barlow_symmetric_confirmation_20261211"
CALIBRATED = PROJECT / "covherding_balanced_coverage_20261211/barlow/orders/pc_calibrated.npz"
METHODS = ("maxherding","probcover","pc_calibrated","uherding","inner_bootstrap_support","outer_bootstrap_support")


def scores():
    manifest = json.loads((ARCHIVE / "inputs/provenance.json").read_text())["files"]
    clean = np.load(manifest["train.labels"])
    human = PROJECT / "cifar100n_expansion_20261129/inputs"
    np.testing.assert_array_equal(clean,np.load(human / "clean.npy"))
    human_sha = hashlib.sha256((human / "human.npy").read_bytes()).hexdigest()
    eligible = np.load(ARCHIVE / "inputs/eligible.npy")
    histories, hashes = {}, {}
    for draw in (0,1,2):
        root = ARCHIVE if draw == 0 else STUDY / f"draw_{draw}"
        plan = json.loads((root / "plan.json").read_text())
        assert plan["noises"]["cifar100n"]["observed_sha256"] == human_sha
        np.testing.assert_array_equal(eligible,np.load(root / "inputs/eligible.npy"))
        conditions = ("sym20","sym30","sym40","sym50") + (("clean","cifar100n") if draw == 0 else ())
        for c in conditions:
            noise = plan["noises"][c]
            path = Path(noise["observed_path"])
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha == noise["observed_sha256"]
            labels = np.load(path)
            hashes[draw,c] = sha
            for method in METHODS:
                group = "geometry" if method in ("maxherding","probcover") else c
                order = CALIBRATED if method == "pc_calibrated" else root / "orders" / group / f"{method}.npz"
                if not order.is_file():
                    continue
                with np.load(order) as h:
                    ids = h["rows"][:1400]
                    np.testing.assert_array_equal(ids,eligible[h["local"][:1400]])
                    assert len(ids)==len(np.unique(ids))==1400
                    if method not in ("pc_calibrated","maxherding","probcover"):
                        np.testing.assert_array_equal(labels[ids], h["known"][:1400])
                histories[draw,c,method] = ids, labels[ids]
    train,test,truth = (np.load(manifest[k],mmap_mode="r") for k in ("train.features","test.features","test.labels"))
    counts = nearest_counts(train,test,truth,histories)
    for (draw,c,method),correct in counts.items():
        ids,y = histories[draw,c,method]
        for b,count in zip(BUDGETS,correct):
            if b in (100,400,800,1400):
                yield (draw,c,method,b,hashes[draw,c],int(np.count_nonzero(y[:b]!=clean[ids[:b]])),
                       count,len(test),100*count/len(test))


if __name__ == "__main__":
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["draw","condition","method","budget","annotation_sha256","incorrect_labels","correct","test_count","one_nn"])
    out.writerows(scores())
