"""Inspect class imbalance only after all annotation-independent orders have been sealed."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/"graph_variance_weight_20261211"
BANKS = ("byol", "simclr", "imagenet50")


def inspect(bank):
    directory = ROOT/bank
    audit = json.loads((directory/"order_audit.json").read_text())
    assert set(audit["arms"]) == {"ild_max","ild_pc"}
    with (directory/"candidate_nn.csv").open() as stream:
        scores = {(r["method"], int(r["budget"])):r for r in csv.DictReader(stream)
                  if r["condition"] == "clean"}
    assert len(scores) == 28
    for name, arm in audit["arms"].items():
        assert arm["unit_replay"] == 1400
        with np.load(directory/"evaluation/orders/clean"/(name+".npz")) as record:
            rows, labels = record["rows"], record["known"]
        assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest() == arm["order_sha256"]
        assert len(rows) == len(labels) == 1400 and labels.min() >= 0 and labels.max() < audit["classes"]
        for b in range(100,1401,100):
            check = hashlib.sha256()
            for v in (rows[:b], labels[:b]):
                a = np.ascontiguousarray(v, dtype=np.int64)
                check.update(str(a.shape).encode())
                check.update(a.tobytes())
            assert check.hexdigest() == scores[name,b]["membership_key"]
            p = np.bincount(labels[:b], minlength=audit["classes"]) / b
            yield (bank,name,b,np.count_nonzero(p),round(1/np.dot(p,p),6),audit["classes"])


def intervals(bank):
    """Pair test images over the whole clean curve, with equal class mass."""
    metadata = json.loads((ROOT/bank/"evaluation_manifest.json").read_text())
    view = (ROOT.parent/"cifar100_published_controls_45k_20261129" if bank == "byol" else
            Path(metadata["source"])/"npc_reference")
    test = view/"inputs/test_targets.npy"
    assert hashlib.sha256(test.read_bytes()).hexdigest() == metadata["test_targets_sha256"]
    truth = np.load(test)
    classes, n = np.unique(truth,return_counts=True)
    assert np.all(n == n[0]) and len(truth) == metadata["test_count"]

    def hits(method, base, filename):
        with (base/bank/filename).open() as f:
            rows = [r for r in csv.DictReader(f) if r["method"] == method and r["condition"] == "clean"]
        assert len(rows) == 14 and all(r["annotation_sha256"] == metadata["annotations"]["clean"][1] for r in rows)
        with np.load(base/bank/"evaluation/one_nn_predictions/clean"/(method+".npz")) as data:
            np.testing.assert_array_equal(data["budgets"], np.arange(100,1401,100))
            correct = data["predictions"] == truth
        measured = [float(r["one_nn"]) for r in sorted(rows,key=lambda r:int(r["budget"]))]
        np.testing.assert_allclose(100*correct.mean(axis=1),measured,atol=1e-6,rtol=0)
        return 100*correct.mean(axis=0)

    for method in ("ild_pc","ild_max"):
        per_image = hits(method,ROOT,"candidate_nn.csv")
        for ref in ("probcover","maxherding"):
            delta = per_image - hits(ref,BASE,"reference_nn.csv")
            y = np.stack([delta[truth == c] for c in classes])
            se = np.sqrt(np.sum(y.var(axis=1,ddof=1) / n))/len(classes)
            mu = delta.mean()
            yield (bank,method,ref,len(truth),mu,mu-1.96*se,mu+1.96*se)


if __name__ == "__main__":
    records = [row for bank in BANKS for row in inspect(bank)]
    with (ROOT/"class_coverage.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("bank","method","budget","classes_seen","effective_classes","total_classes"))
        writer.writerows(records)
    values = [row for bank in BANKS for row in intervals(bank)]
    with (ROOT/"paired_test_intervals.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("bank","method","reference","test_count","clean_1nn_mean_pp","low95_pp","high95_pp"))
        writer.writerows(values)
