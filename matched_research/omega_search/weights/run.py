"""Execute the original MaxHerding pipeline with one replaced target weight."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from deep_al.vast_noisy.herding20261119 import worker
from weights import target_weights

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
REFERENCE = PROJECTS / "cifar100_herding_20261119/study"
HUMAN = PROJECTS / "cifar100n_expansion_20261129"
ROOT = PROJECTS / "cifar100_omega_bootstrap_20261129"
CONDITIONS = ("clean", "sym20", "sym30", "sym50", "asym20", "asym30", "asym50", "cifar100n")
ARMS = ("bootstrap", "second")


def prepare():
    plan = worker.checked_plan(REFERENCE)
    human_plan = worker.source.read(HUMAN / "herding/reference/plan.json")
    clean_path = Path(worker.source.read(REFERENCE / "inputs/provenance.json")["files"]["train.labels"])
    np.testing.assert_array_equal(np.load(clean_path), np.load(HUMAN / "inputs/clean.npy"))
    plan["noises"]["cifar100n"] = human_plan["noises"]["cifar100n"]
    plan["methods"] = list(ARMS)
    plan["tasks"] = []
    for condition in CONDITIONS:
        ref = human_plan if condition == "cifar100n" else worker.source.read(REFERENCE / "plan.json")
        base = next(t for t in ref["tasks"] if t["condition"] == condition and t["method"] == "maxherding")
        for method in ARMS:
            plan["tasks"].append(dict(base, id=f"{condition}_{method}", method=method))
    plan["requested_evaluations"] = len(plan["tasks"]) * len(plan["budgets"])
    (ROOT / "inputs").symlink_to(REFERENCE / "inputs", target_is_directory=True)
    (ROOT / "uniform").mkdir()
    shutil.copy2(REFERENCE / "uniform/after_0000.npz", ROOT / "uniform/after_0000.npz")
    (ROOT / "plan.json").write_text(json.dumps(plan, indent=2))


def execute(index):
    from snapshot_io import use_copied_inputs
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    arm = task["method"]
    if task["id"] == "cifar100n_bootstrap":
        original_checkpoint = worker.evaluate.checkpoint
        prior_run = PROJECTS / "cifar100_risk_native_20261129/trajectories/cifar100n_bootstrap"

        def reuse_same_fit(root, folder, plan, task, arrays, selected, observed, remaining, prior):
            fit_dir = prior_run / f"budget_{len(selected):04d}"
            result_path = fit_dir / "metrics.json"
            if result_path.exists():
                fit = worker.source.read(result_path)
                key = worker.study.membership_key(selected, observed)
                if fit["membership_key"] == key:
                    prior = dict(prior)
                    prior[key] = str(fit_dir / "classifier/result.json")
            return original_checkpoint(root, folder, plan, task, arrays, selected, observed, remaining, prior)

        worker.evaluate.checkpoint = reuse_same_fit
    matrix = worker.similarity(plan)
    original = worker.study.acquisition_weights
    # Reuse the native callback carrying only the observations acquired so far.
    def replay(graph, labeled, observed, classes):
        return target_weights(matrix, labeled, observed, arm), {}

    def weights(method, pool_size, labeled, js=None, margin=None):
        if method != arm:
            raise ValueError(method)
        return original("js", pool_size, labeled, js=js)

    worker.js_replay = replay
    worker.study.acquisition_weights = weights
    worker.run(ROOT, plan, task)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, nargs="?")
    args = p.parse_args()
    if args.index is None:
        prepare()
    else:
        execute(args.index)
