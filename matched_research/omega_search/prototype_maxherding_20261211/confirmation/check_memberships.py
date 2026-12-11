"""Cross-check every fixed gallery, observed label and nested purchase against its manifest."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUDGETS = range(100, 1401, 100)


def checksum(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def key(rows, observations):
    digest = hashlib.sha256()
    for v in (rows, observations):
        a = np.ascontiguousarray(v, dtype=np.int64)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def verify():
    result = []
    for manifest in sorted(ROOT.glob("20*/*/manifest.json")):
        proof = json.loads(manifest.read_text())
        folder = manifest.parent
        eligible = np.load(folder / "inputs/eligible.npy")
        for case, sha in proof["annotations"].items():
            path = Path(proof["noise_paths"][case])
            assert checksum(path) == sha
            obs = np.load(path)
            for m, order_sha in proof["orders"].items():
                with np.load(folder / "orders" / case / f"{m}.npz") as source:
                    rows = source["rows"]
                    labels = source["known"]
                    np.testing.assert_array_equal(rows, eligible[source["local"]])
                    np.testing.assert_array_equal(labels, obs[rows])
                assert len(np.unique(rows)) == len(rows) == 1400
                assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest() == order_sha
                for b in BUDGETS:
                    result.append(dict(bank=proof["bank"], draw=proof["draw"], condition=case,
                        method=m, budget=b, seed=0, annotation_sha256=sha, membership_key=key(rows[:b], labels[:b])))
    assert len(result) == 1344
    with (ROOT/"order_keys.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)


if __name__=="__main__":
    verify()
