"""Factorial arm: calibrated classifier uncertainty times nearest-label instability."""
import argparse
from pathlib import Path

import numpy as np

import native
from native import worker
from original_bootstrap import target_weights
from snapshot_io import use_copied_inputs


ROOT = native.PROJECTS / "cifar100_margin_backup_20261202"


def reference_query(condition):
    if condition in ("asym40", "sym40"):
        source = native.GRID
    elif condition == "cifar100n":
        source = native.HUMAN.parent / "herding/reference"
    else:
        source = native.STOCK
    return source / "trajectories" / f"{condition}_uherding" / "query_02.npz"


def run(index):
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    matrix = worker.similarity(plan)
    arrays, eligible, cfg = worker.load_data(ROOT, plan)
    features = np.asarray(arrays["train.features"][eligible])
    normalized = worker.a.unit_features(features)
    original = worker.study.acquisition_weights
    folder = ROOT / "trajectories" / task["id"]

    def score(graph, labeled, observed, classes):
        if len(labeled) == 100:
            # Both arms have exactly the same first round. Reuse its fitted margin.
            with np.load(reference_query(task["condition"])) as first:
                np.testing.assert_array_equal(labeled, first["previous_local_rows"])
                v = first["weights"]
        else:
            v, _ = worker.evaluate.calibrated_margin(
                features, normalized, labeled, observed, cfg, folder / f"calibration_{len(labeled):04d}")
        additive = target_weights(matrix, labeled, observed, "bootstrap")
        return v * additive, dict(margin=v, additive=additive)

    def acquisition(method, size, labeled, js=None, margin=None):
        if method != "margin_bootstrap":
            raise ValueError(method)
        return original("js", size, labeled, js=js)

    worker.js_replay = score
    worker.study.acquisition_weights = acquisition
    worker.run(ROOT, plan, task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "collect", *map(str, range(10))])
    action = parser.parse_args().action
    native.ROOT = ROOT
    native.METHODS = ("margin_bootstrap",)
    if action == "prepare":
        native.prepare()
    elif action == "collect":
        native.collect()
    else:
        run(int(action))
