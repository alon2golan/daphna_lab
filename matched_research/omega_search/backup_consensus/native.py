"""Run the original full-pool MaxHerding worker with only its weight replaced."""
import argparse
import csv
from pathlib import Path

import numpy as np

from deep_al.vast_noisy.herding20261119 import worker

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
ROOT = PROJECTS / "cifar100_backup_consensus_20261202"
GRID = PROJECTS / "cifar100_grid_fill_20261201"
STOCK = PROJECTS / "cifar100_herding_20261119/study"
HUMAN = PROJECTS / "cifar100n_expansion_20261129/inputs"
HUMAN_HASH = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
CONDITIONS = ("cifar100n", "sym40", "clean", "asym40", "sym20", "asym20", "sym30", "asym30", "sym50", "asym50")
METHODS = ("backup_consensus", "backup_plurality")


def prepare():
    plan = worker.checked_plan(GRID)
    provenance = worker.source.read(GRID / "inputs/provenance.json")
    clean = Path(provenance["files"]["train.labels"])
    digest = worker.a.manifests.file_hash
    if digest(clean) != provenance["sha256"]["train.labels"] or digest(HUMAN / "human.npy") != HUMAN_HASH:
        raise ValueError("Changed CIFAR-100 training labels or official CIFAR-100N vector")
    np.testing.assert_array_equal(np.load(clean), np.load(HUMAN / "clean.npy"))
    human = plan["noises"]["cifar100n"]
    if human["observed_sha256"] != HUMAN_HASH or digest(human["observed_path"]) != HUMAN_HASH:
        raise ValueError("Unexpected human annotations in the native plan")
    if (plan["seed"], plan["epochs"], plan["eligible_count"], plan["test_count"], plan["validation_count"]) != (0, 300, 45000, 10000, 5000):
        raise ValueError("Unexpected evaluation plan")
    if plan["budgets"] != list(range(100, 2001, 100)) or set(CONDITIONS) != set(plan["noises"]):
        raise ValueError("Unexpected budgets or noise settings")
    plan["methods"] = list(METHODS)
    plan["tasks"] = [
        dict(id=f"{condition}_{method}", method=method, condition=condition,
             noise_type=plan["noises"][condition]["type"], noise_rate=plan["noises"][condition]["requested_rate"])
        for condition in CONDITIONS for method in METHODS
    ]
    plan["requested_evaluations"] = len(plan["tasks"]) * len(plan["budgets"])
    if not (ROOT / "inputs").exists():
        (ROOT / "inputs").symlink_to(GRID / "inputs", target_is_directory=True)
    uniform = ROOT / "uniform/after_0000.npz"
    uniform.parent.mkdir(exist_ok=True)
    if not uniform.exists():
        uniform.symlink_to(STOCK / "uniform/after_0000.npz")
    worker.write(ROOT / "plan.json", plan)


def run(index):
    from snapshot_io import use_copied_inputs
    from weights import target_weights

    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    matrix = worker.similarity(plan)
    original = worker.study.acquisition_weights

    def replay(graph, labeled, observed, classes):
        return target_weights(matrix, labeled, observed, task["method"]), {}

    def weights(method, size, labeled, js=None, margin=None):
        if method != task["method"]:
            raise ValueError("Unexpected weight callback")
        return original("js", size, labeled, js=js)

    worker.js_replay = replay
    worker.study.acquisition_weights = weights
    worker.run(ROOT, plan, task)


def collect():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    with np.load(STOCK / "uniform/after_0000.npz") as shared:
        initial = eligible[shared["local_indices"]]
    output = []
    for task in plan["tasks"]:
        folder = ROOT / "trajectories" / task["id"]
        metrics = sorted(folder.glob("budget_*/metrics.json"))
        if not metrics:
            continue
        with (folder / "acquisitions.csv").open() as f:
            queries = list(csv.DictReader(f))
        rows = np.array([int(r["row_index"]) for r in queries])
        labels = np.array([int(r["observed_annotation"]) for r in queries])
        noise = plan["noises"][task["condition"]]
        oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
        np.testing.assert_array_equal(labels, oracle.query(rows))
        np.testing.assert_array_equal(rows[:100], initial)
        if len(np.unique(rows)) != len(rows):
            raise ValueError("Duplicate purchase")
        for path in metrics:
            score = worker.source.read(path)
            b = int(path.parent.name.split("_")[-1])
            key = worker.study.membership_key(rows[:b], labels[:b])
            if (score["full_test_count"],score["id"],score["annotation_budget"],score["membership_key"]) != (10000,task["id"],b,key):
                raise ValueError(f"Invalid fitted membership or evaluation: {path}")
            output.append(dict(condition=task["condition"], method=task["method"], budget=b, seed=plan["seed"],
                               mlp=score["classifier_accuracy_percent"], one_nn=score["accuracy_1nn_percent"],
                               membership_key=key, annotation_sha256=noise["observed_sha256"]))
    if output:
        temp = ROOT / "native.csv.pending"
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
        temp.replace(ROOT / "native.csv")
    print(len(output), "verified native scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "collect", *map(str, range(20))])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "collect":
        collect()
    else:
        run(int(action))
