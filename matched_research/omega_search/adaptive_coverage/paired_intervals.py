"""Paired test-image intervals for the average effect over a complete budget curve."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from export import folder as baseline_folder
from nearest import write
from native import worker


BUDGETS = range(400, 2001, 100)
REFERENCES = ("maxherding", "uherding", "bootstrap")


def records(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    table = {(r["method"], r["condition"], int(r["budget"])): r for r in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate checkpoint in {path}")
    return table


def correct(folder, row, truth, ids):
    budget = int(row["budget"])
    meta = json.loads((folder / f"budget_{budget:04d}/metrics.json").read_text())
    if (meta["annotation_budget"], meta["membership_key"], meta["full_test_count"]) != (budget, row["membership_key"], len(ids)):
        raise ValueError("Prediction file uses another budget, purchase history or test set")
    model = Path(meta["classifier_checkpoint"]).parent
    np.testing.assert_array_equal(np.load(model / "test_sample_ids.npy"), ids)
    mlp = np.load(model / "test_predictions.npy")
    with np.load(meta["predictions_1nn"]) as nn:
        np.testing.assert_array_equal(nn["test_sample_ids"], ids)
        knn = nn["predictions"]
    result = np.stack((mlp == truth, knn == truth)).astype(np.int8)
    np.testing.assert_allclose(100*result.mean(axis=1), [float(row["mlp"]), float(row["one_nn"])], atol=1e-5)
    return result


def stratified_interval(delta, truth):
    # Average within each test image first; budgets on one trajectory are correlated.
    by_image = delta.mean(axis=0)
    estimate = 100 * by_image.mean()
    variance = 0.
    for label in np.unique(truth):
        sample = by_image[truth == label]
        variance += len(sample) * sample.var(ddof=1) / len(truth)**2
    radius = 1.96 * 100 * np.sqrt(variance)
    return estimate, estimate-radius, estimate+radius


def collect(root, reference_table, extra=()):
    candidate = records(root / "accuracy.csv")
    controls = records(reference_table)
    references = {name:(controls,None) for name in REFERENCES}
    for directory, name in extra:
        if name in references:
            raise ValueError(f"Duplicate reference {name}")
        location = Path(directory)
        table = location if location.is_file() else location/"accuracy.csv"
        references[name] = (records(table),table.parent)
    prov = worker.source.read(root / "inputs/provenance.json")
    for field in ("test.sample_ids","test.labels"):
        if worker.a.manifests.file_hash(prov["files"][field]) != prov["sha256"][field]:
            raise ValueError(f"Changed test input {field}")
    ids = np.load(prov["files"]["test.sample_ids"])
    truth = np.load(prov["files"]["test.labels"])
    if len(np.unique(ids)) != 10000 or np.unique(truth, return_counts=True)[1].tolist() != [100]*100:
        raise ValueError("Expected the original class-balanced clean CIFAR-100 test set")
    output = []
    pending = []
    for arm, condition in sorted({(m,c) for m,c,_ in candidate}):
        if not all((arm,condition,b) in candidate for b in BUDGETS):
            continue
        a = np.stack([correct(root / "trajectories" / f"{condition}_{arm}",
                              candidate[arm,condition,b],truth,ids) for b in BUDGETS])
        for ref,(ref_table, location) in references.items():
            if ref==arm:
                continue
            if any((ref,condition,b) not in ref_table for b in BUDGETS):
                if location is None:
                    raise ValueError(f"Incomplete primary reference {ref} {condition}")
                pending.append((arm,condition,ref))
                continue
            before = []
            for b in BUDGETS:
                row = ref_table[ref,condition,b]
                if row["annotation_sha256"] != candidate[arm,condition,b]["annotation_sha256"] or row["seed"] != candidate[arm,condition,b]["seed"]:
                    raise ValueError("Unmatched training annotations or initialization")
                folder = baseline_folder(condition,ref) if location is None else location/"trajectories"/f"{condition}_{ref}"
                before.append(correct(folder,row,truth,ids))
            deltas = a - np.stack(before)
            for metric, d in zip(("mlp","one_nn"), deltas.transpose(1,0,2)):
                mean, lo, hi = stratified_interval(d,truth)
                output.append(dict(method=arm, condition=condition, reference=ref, metric=metric,
                                   budgets=len(BUDGETS), test_images=len(truth), mean_pp=mean,
                                   lower_95_pp=lo, upper_95_pp=hi))
    if output:
        write(root / "paired_intervals.csv", output)
    print(len(output), "verified complete-curve paired test-image intervals")
    if pending:
        print("Additional reference curves still incomplete:", pending)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("reference_table", type=Path)
    cli.add_argument("--extra",nargs=2,action="append",default=[],metavar=("STUDY_OR_CSV","ARM"))
    args = cli.parse_args()
    collect(args.root, args.reference_table, args.extra)
