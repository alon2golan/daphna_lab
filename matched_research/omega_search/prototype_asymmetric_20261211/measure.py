"""Evaluate archived MaxHerding labels in the exact frozen prototype geometries."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "prototype_maxherding_20261211"
sys.path.insert(0, str(PREVIOUS))
import maxhead


def frozen_banks(bank, train, test, functions):
    folder = (PREVIOUS / bank / "geometry" if bank == "imagenet50"
              else maxhead.PROTO / "confirmation" / bank / "geometry")
    manifest = maxhead.t.read(folder / "manifest.json")
    features = {}
    for method in ("local", "global"):
        paths = [folder / f"{method}_{part}.npy" for part in ("train", "test")]
        for path in paths:
            if maxhead.t.sha(path) != manifest["files"][path.name]:
                raise ValueError(f"Changed prototype features: {path}")
        features[method] = tuple(np.load(path, mmap_mode="r") for path in paths)
    mean = train.mean(axis=0)
    features["simple"] = tuple(functions["unit"](x - mean) for x in (train, test))
    return features, {"geometry_manifest_sha256": maxhead.t.sha(folder / "manifest.json")}


def shared_rows(path):
    with path.open() as stream:
        return {(r["condition"], int(r["budget"])): r for r in csv.DictReader(stream)
                if r["condition"] in ("clean", "cifar100n") and r["sample"] == "official_test"}


def measure(bank):
    maxhead.t.CASES = ("clean", "asym20", "asym30", "asym40", "asym50", "cifar100n")
    maxhead.ROOT = ROOT
    maxhead.feature_banks = frozen_banks
    maxhead.run(bank)
    new = shared_rows(ROOT / bank / "accuracy.csv")
    old = shared_rows(PREVIOUS / bank / "accuracy.csv")
    if new.keys() != old.keys() or len(new) != (14 if bank == "imagenet50" else 28):
        raise ValueError("Incomplete original-condition replay")
    for key, row in new.items():
        reference = old[key]
        for field in ("membership_key", "annotation_sha256", "test_count", "seed"):
            if row[field] != reference[field]:
                raise ValueError(f"Replay mismatch at {key}, {field}")
        for metric in ("local", "global", "simple", "one_nn_all"):
            np.testing.assert_allclose(float(row[metric]), float(reference[metric]), rtol=0, atol=1e-6)
    print(f"Verified all four original readouts at {len(new)} shared checkpoints", flush=True)
    (ROOT / bank / "verified.txt").write_text(f"{len(new)} original checkpoints reproduced\n")


if __name__ == "__main__":
    measure(sys.argv[1])
