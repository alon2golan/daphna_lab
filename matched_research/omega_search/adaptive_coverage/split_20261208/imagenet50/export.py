"""Export only metrics matching the saved acquisition order, oracle and score cache."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
COLUMNS = "condition budget method mlp one_nn annotation_sha256 seed membership_key".split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def membership(rows, labels):
    h = hashlib.sha256()
    for array in (rows, labels):
        array = np.ascontiguousarray(array, dtype=np.int64)
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def run():
    hashes = json.loads((INPUT / "annotation_hashes.json").read_text())
    eligible = np.load(INPUT / "eligible.npy")
    val = np.load(INPUT / "validation.npy")
    assert not np.intersect1d(val, eligible).size
    test = np.load(INPUT/"bank/test_targets.npy")
    assert len(test) == 2500 and len(np.unique(test)) == 50
    result = {}
    for c, digest in hashes.items():
        noise_path = INPUT / (c + ".npy")
        assert sha(noise_path) == digest
        oracle = np.load(noise_path)
        for path in sorted((ROOT/"orders"/c).glob("*.npz")):
            m = path.name.removesuffix(".npz").removesuffix(".partial")
            with np.load(path) as z:
                rows, labels = z["rows"], z["known"]
                np.testing.assert_array_equal(eligible[z["local"]], rows)
            np.testing.assert_array_equal(labels, oracle[rows])
            assert len(np.unique(rows)) == len(rows)
            for b in range(100, len(rows)+1, 100):
                key = membership(rows[:b], labels[:b])
                cached = ROOT/"scores"/(key+".json")
                if not cached.exists():
                    continue
                metrics = json.loads(cached.read_text())
                assert metrics["test_count"] == len(test)
                for k in ("mlp", "one_nn"):
                    score = metrics[k]
                    assert 0 <= score <= 100 and np.isclose(score*25, round(score*25))
                row = dict(condition=c,budget=b,method=m,mlp=metrics["mlp"],one_nn=metrics["one_nn"],
                           annotation_sha256=digest,seed=0,membership_key=key)
                if (c,m,b) in result:
                    assert result[c,m,b] == row
                result[c,m,b] = row
    out = ROOT/"accuracy.csv"
    tmp = out.with_suffix(".pending.csv")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result[k] for k in sorted(result))
    tmp.replace(out)
    print(len(result), "verified cells", flush=True)


if __name__ == "__main__":
    run()
