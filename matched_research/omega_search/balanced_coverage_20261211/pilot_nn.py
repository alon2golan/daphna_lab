"""Secondary cosine 1NN pilot on the same acquisition orders as the native MLP."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from curve_readout import BUDGETS, nearest_counts
from snapshot import ARMS, CAMPAIGN, PROJECT, membership


def score(bank):
    root = CAMPAIGN / bank
    if bank == "imagenet50":
        source = PROJECT / "imagenet50_covsplit_20261208/inputs"
        files = [source / f"bank/{s}_features.npy" for s in ("train","test")] + [source / "bank/test_targets.npy"]
        digests = json.loads((source / "annotation_hashes.json").read_text())
        labels = {c:(source / f"{c}.npy", h) for c,h in digests.items()}
    else:
        source = PROJECT / "cifar100_covsplit_20261208" / bank / "inputs"
        manifest = json.loads((source / "provenance.json").read_text())["files"]
        files = [manifest[k] for k in ("train.features","test.features","test.labels")]
        plan = json.loads((source.parent / "plan.json").read_text())
        labels = {c:(Path(n["observed_path"]), n["observed_sha256"]) for c,n in plan["noises"].items()}
        human = PROJECT / "cifar100n_expansion_20261129/inputs"
        np.testing.assert_array_equal(np.load(manifest["train.labels"]), np.load(human / "clean.npy"))
        assert hashlib.sha256((human / "human.npy").read_bytes()).hexdigest() == labels["cifar100n"][1]
    eligible = np.load(source / "eligible.npy")
    np.testing.assert_array_equal(eligible,np.load(root / "eligible.npy"))
    train,test,truth = (np.load(path,mmap_mode="r") for path in files)
    histories = {}
    for c,(path,sha) in labels.items():
        if c not in ("clean","sym20","sym30","sym40","sym50","asym40","cifar100n"):
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        observed = np.load(path)
        for method in ARMS:
            with np.load(root / "orders" / f"{method}.npz") as h:
                ids = h["rows"]
                np.testing.assert_array_equal(ids,eligible[h["local"]])
            assert len(np.unique(ids))==len(ids)==1400
            histories[c,method] = ids,observed[ids]
    counts = nearest_counts(train,test,truth,histories)
    for (c,m),correct in counts.items():
        ids,y = histories[c,m]
        for b,n in zip(BUDGETS,correct):
            if b in (100,400,800,1400):
                yield (bank,c,m,b,0,labels[c][1],membership(ids[:b],y[:b]),n,len(test),100*n/len(test))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",choices=("byol","simclr","imagenet50"))
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["bank","condition","method","budget","seed","annotation_sha256","membership_key","correct","test_count","one_nn"])
    out.writerows(score(cli.parse_args().bank))
