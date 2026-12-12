"""Inspect class imbalance only after all annotation-independent orders have been sealed."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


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


if __name__ == "__main__":
    records = [row for bank in ("byol","simclr","imagenet50") for row in inspect(bank)]
    with (ROOT/"class_coverage.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("bank","method","budget","classes_seen","effective_classes","total_classes"))
        writer.writerows(records)
