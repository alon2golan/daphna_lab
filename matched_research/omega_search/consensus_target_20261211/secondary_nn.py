"""Early cosine 1NN readout, with no new acquisition or classifier fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from curve_readout import BUDGETS, nearest_counts

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P / "covherding_consensus_target_20261211"
BASE = P / "covherding_balanced_coverage_20261211"
ARM = "consensus_target"


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(bank):
    src = P / ("imagenet50_covsplit_20261208" if bank=="imagenet50" else "cifar100_covsplit_20261208/simclr")
    root = ROOT/bank
    conds = ["clean","sym20","sym30","sym40","sym50"]
    if bank == "simclr":
        conds.append("cifar100n")
        data = json.loads((src/"inputs/provenance.json").read_text())["files"]
        paths = [data[k] for k in ("train.features","test.features","test.labels")]
        noise = json.loads((src/"plan.json").read_text())["noises"]
        labels = {c:(Path(n["observed_path"]),n["observed_sha256"]) for c,n in noise.items()}
        human = P/"cifar100n_expansion_20261129/inputs"
        np.testing.assert_array_equal(np.load(data["train.labels"]),np.load(human/"clean.npy"))
    else:
        paths = [src/"inputs/bank"/v for v in ("train_features.npy","test_features.npy","test_targets.npy")]
        hashes = json.loads((src/"inputs/annotation_hashes.json").read_text())
        labels = {c:(src/"inputs"/f"{c}.npy",h) for c,h in hashes.items()}
    eligible = np.load(src/"inputs/eligible.npy")
    with np.load(root/"orders"/(ARM+".npz")) as order:
        ids = order["rows"]
        np.testing.assert_array_equal(eligible[order["local"]],ids)
    assert len(ids)==len(np.unique(ids))==1400
    histories = {}
    for c in conds:
        path, digest = labels[c]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        y = np.load(path)[ids]
        with np.load(root/"evaluation/orders"/c/(ARM+".npz")) as archived:
            np.testing.assert_array_equal(archived["known"],y)
            np.testing.assert_array_equal(archived["rows"],ids)
        histories[c,ARM] = ids,y
    train,test,truth = [np.load(f,mmap_mode="r") for f in paths]
    counts = nearest_counts(train,test,truth,histories)
    pc = csv_rows(BASE/bank/"accuracy.csv")
    result = []
    for c in conds:
        refs={("pc_calibrated",int(r["budget"])):r for r in pc if r["method"]=="pc_calibrated" and r["condition"]==c}
        for m in ("maxherding","uherding","probcover"):
            for r in csv_rows(src/"trajectories"/f"{c}_{m}"/"accuracy.csv"):
                refs[m,int(r["budget"])]=r
        for b,n in zip(BUDGETS,counts[c,ARM]):
            if b not in (100,400,800,1400):continue
            acc=100*n/len(truth)
            for m in ("maxherding","uherding","probcover","pc_calibrated"):
                r=refs[m,b]
                assert (r["annotation_sha256"],r["seed"])==(labels[c][1],"0")
                result.append(dict(bank=bank,condition=c,budget=b,method=ARM,reference=m,seed=0,
                    annotation_sha256=labels[c][1],correct=int(n),test_count=len(truth),one_nn=acc,
                    reference_one_nn=float(r["one_nn"]),one_nn_delta=acc-float(r["one_nn"])))
    out=root/"secondary_nn.csv"
    temp=out.with_suffix(".pending")
    with temp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        w.writeheader();w.writerows(result)
    temp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=["simclr","imagenet50"])
    main(p.parse_args().bank)
