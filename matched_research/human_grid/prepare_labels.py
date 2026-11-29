"""Extract aligned CIFAR-100N fine labels from the pinned authors' archive."""
import argparse
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

SOURCE = "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/49df7d8a69e355470c77c1c2f2424916325a394b/data/CIFAR-100_human.pt"
DIGEST = "bd2d80409754d420292d622e15e25248ba21e37d27429efac49c8da723f44394"


def prepare(archive, bank_targets, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected annotation archive")
    with zipfile.ZipFile(archive) as source:
        records = pickle.loads(source.read("CIFAR-100_human/data.pkl"), encoding="latin1")
    clean, human = (np.asarray(records[k], dtype=np.int64) for k in ("clean_label", "noisy_label"))
    if clean.shape != (50000,) or human.shape != clean.shape or not np.all((human >= 0) & (human < 100)):
        raise ValueError("Invalid fine-label vectors")
    np.testing.assert_array_equal(clean, np.load(bank_targets, allow_pickle=False))
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=SOURCE, source_sha256=DIGEST, disagreements=int((clean != human).sum()), rows=len(clean))
    for name, labels in (("clean", clean), ("human", human)):
        target = output / (name + ".npy")
        np.save(target, labels, allow_pickle=False)
        manifest[name + "_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "bank_targets", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.bank_targets, args.output)
