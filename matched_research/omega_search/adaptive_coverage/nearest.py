"""Replay each acquired history against its matched annotations with the native 1NN."""
import argparse
import csv
from pathlib import Path

import numpy as np

from native import STOCK, worker


def histories(root, plan):
    groups = {}
    for task in plan["tasks"]:
        method, condition = task["method"], task["condition"]
        candidates = [root / f"{tag}{method}.npz"
                      for tag in ("", "geometry_", condition + "_")]
        found = [path for path in candidates if path.is_file()]
        if len(found) != 1:
            raise ValueError(f"Expected one history for {condition} {method}, got {found}")
        groups.setdefault((method, found[0]), []).append(condition)
    return list(groups.items())


def replay(root, plan, index, expected_first=None):
    (method, path), conditions = histories(root, plan)[index]
    arrays, eligible, _ = worker.load_data(root, plan)
    with np.load(path) as archive:
        ordered, local = archive["rows"], archive["local"]
        recorded = archive.get("known")
    np.testing.assert_array_equal(eligible[local], ordered)
    if expected_first is None:
        with np.load(STOCK / "uniform/after_0000.npz") as initial:
            expected_first = initial["local_indices"]
    np.testing.assert_array_equal(expected_first, local[:100])
    if len(ordered) != max(plan["budgets"]) or len(np.unique(ordered)) != len(ordered):
        raise ValueError(f"Invalid ordered history {path}")
    features = worker.a.unit_features(arrays["train.features"][ordered])
    test = worker.a.unit_features(arrays["test.features"])
    source = worker.source.read(root / "inputs/provenance.json")
    target_file = Path(source["files"]["test.labels"])
    if worker.a.manifests.file_hash(target_file) != source["sha256"]["test.labels"]:
        raise ValueError("Test labels differ from the original feature bank")
    targets = np.load(target_file)
    labels = {}
    for condition in conditions:
        noise = plan["noises"][condition]
        labels[condition] = worker.AcquiredOracle(
            noise["observed_path"], eligible, noise["observed_sha256"]).query(ordered)
        if recorded is not None and recorded.size:
            np.testing.assert_array_equal(labels[condition], recorded)
    records = []
    for budget in plan["budgets"]:
        _, nearest = worker.evaluate.one_nn(features[:budget], np.arange(budget), test, device="cpu")
        for condition, observed in labels.items():
            records.append(dict(condition=condition, method=method, budget=budget, seed=plan["seed"],
                                one_nn=float(np.mean(observed[nearest] == targets) * 100),
                                membership_key=worker.study.membership_key(ordered[:budget], observed[:budget]),
                                annotation_sha256=plan["noises"][condition]["observed_sha256"]))
    write(root / f"nn_part_{index}.csv", records)


def write(path, rows):
    tmp = path.with_suffix(".pending")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def collect(root, plan):
    rows = []
    for index in range(len(histories(root, plan))):
        with (root / f"nn_part_{index}.csv").open() as handle:
            rows.extend(csv.DictReader(handle))
    actual = [(r["condition"], r["method"], int(r["budget"])) for r in rows]
    expected = {(t["condition"], t["method"], b) for t in plan["tasks"] for b in plan["budgets"]}
    if len(set(actual)) != len(rows) or set(actual) != expected:
        raise ValueError("Incomplete 1NN grid")
    write(root / "one_nn.csv", rows)
    print(len(rows), "paired 1NN results")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("index", nargs="?", type=int)
    options = args.parse_args()
    study = Path(__file__).resolve().parent
    manifest = worker.checked_plan(study)
    if options.index is None:
        collect(study, manifest)
    else:
        replay(study, manifest, options.index)
