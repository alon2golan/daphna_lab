"""Score the released NPC purchases with the shared all-purchased-label native MLP."""
import argparse
import csv
from pathlib import Path

import numpy as np
import collect_heads
import probcover_head as heads
from snapshot_io import use_copied_inputs

worker = heads.worker
SOURCE = heads.PROJECTS / "cifar100_published_controls_45k_20261129"
PROBCOVER = heads.HEADS
ROOT = heads.PROJECTS / "cifar100_npc_acquisition_heads_20261203"
METHODS = ("npc", "weighted_npc")
heads.HEADS, heads.ACQUIRE, heads.METHODS = ROOT, ROOT / "acquisitions", METHODS
collect_heads.HEADS, collect_heads.ACQUISITIONS = ROOT, heads.ACQUIRE / "runs"


def prepare():
    heads.prepare()  # Validates clean and human labels before indexing.
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    sources = worker.source.read(SOURCE / "inputs/inputs.json")
    np.testing.assert_array_equal(eligible, np.load(sources["eligible_file"]))
    if worker.a.manifests.file_hash(sources["eligible_file"]) != sources["eligible_sha256"]:
        raise ValueError("Released NPC eligible-row digest disagrees with its source manifest")
    lookup = np.full(50000, -1, dtype=int)
    lookup[eligible] = np.arange(len(eligible))
    wanted = set()
    for task in plan["tasks"]:
        condition, method = task["condition"], task["method"]
        noise = plan["noises"][condition]
        oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
        records, previous, bought_labels = [], np.empty(0, dtype=int), np.empty(0, dtype=int)
        for b in plan["budgets"]:
            source = SOURCE / "runs" / condition / method / "fits" / f"{b:05d}"
            metrics = worker.source.read(source / "paired_metrics.json")
            if ((metrics["budget"], metrics["test_count"], metrics["seed"], metrics["condition"], metrics["method"])
                    != (b, 10000, 0, condition, method)
                    or metrics["eligible_sha256"] != sources["eligible_sha256"]
                    or metrics["annotation_sha256"] != noise["observed_sha256"]
                    or Path(metrics["global_history"]) != source / "global_history.npz"):
                raise ValueError(f"Unexpected released checkpoint at {source}")
            with np.load(source / "global_history.npz") as history:
                rows, answers, kept = (history[k].copy() for k in ("global_rows", "observed_labels", "kept"))
            if len(np.unique(rows)) != b or len(rows) != b or not np.isin(rows, eligible).all() or kept.sum() != metrics["kept"]:
                raise ValueError(f"Inconsistent acquisition prefix or AUM count at {source}")
            np.testing.assert_array_equal(rows[:len(previous)], previous)
            bought_labels = np.concatenate([bought_labels, oracle.query(rows[len(previous):])])
            np.testing.assert_array_equal(answers, bought_labels)
            previous = rows
            key = worker.study.membership_key(rows, answers)
            records.append(dict(condition=condition, method=method, budget=b, seed=0, test_count=10000,
                                annotation_sha256=noise["observed_sha256"], membership_key=key, one_nn=metrics["one_nn_all"]))
            wanted.add(key)
        folder = heads.ACQUIRE / "runs" / condition / method
        folder.mkdir(parents=True, exist_ok=True)
        worker.study.save_npz(folder / "history.npz", global_rows=rows, observed_labels=answers, local_indices=lookup[rows])
        with (folder / "metrics.tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        (folder / "metrics.tmp").replace(folder / "metrics.csv")
    prior = worker.source.read(ROOT / "inputs/prior_fits.json")
    for base in (PROBCOVER, heads.GRID):
        prior_plan = worker.checked_plan(base)
        for parameter in ("input_sha256", "seed", "epochs", "validation_count", "test_count", "geometry", "batch_size"):
            if plan[parameter] != prior_plan[parameter]:
                raise ValueError(f"Unmatched native trainer for {base} parameter {parameter}")
        for file in (base / "trajectories").glob("*/budget_*/metrics.json"):
            metrics = worker.source.read(file)
            if metrics["membership_key"] in wanted and metrics["full_test_count"] == 10000:
                prior[metrics["membership_key"]] = metrics["classifier_result"]
    worker.write(ROOT / "verified_prior.json", {k:v for k,v in prior.items() if k in wanted})
    print("Checked 400 released prefixes;", len(wanted), "unique;", len(wanted.intersection(prior)), "exact native fits available", flush=True)


def fit(index):
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    condition, method = task["condition"], task["method"]
    rows, labels, scores = heads.history(condition, method, plan, eligible)
    prior = worker.source.read(ROOT / "verified_prior.json")
    folder = ROOT / "trajectories" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for b, score in zip(plan["budgets"], scores):
        key = score["membership_key"]
        with worker.lock(ROOT / "history_locks" / f"{key}.lock"):
            result = worker.evaluate.checkpoint(ROOT, folder / f"budget_{b:04d}", plan, task, arrays, rows[:b], labels[:b],
                                                eligible[~np.isin(eligible, rows[:b])], prior)
        if key != result["membership_key"] or abs(result["accuracy_1nn_percent"] - float(score["one_nn"])) > .021:
            raise ValueError(f"Different checkpoint or all-purchase 1NN at {condition}/{method}/{b}")
        print(condition, method, b, result["classifier_accuracy_percent"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "fit"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "collect":
        collect_heads.collect(ROOT / "accuracy.csv")
    else:
        fit(args.index)
