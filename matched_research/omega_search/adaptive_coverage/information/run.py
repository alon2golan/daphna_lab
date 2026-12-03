"""Native MaxHerding study with label-independent predictive information weights."""
import argparse
import numpy as np

import density
import native
from density import worker
from design import PredictiveVariance, local_means
from fixed_history import acquire as fixed_acquisition

ROOT = native.PROJECTS / "cifar100_vopt_weights_20261203"
METHODS = ("linear_vopt", "neighbor_vopt")


def acquire(method):
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    features = worker.a.unit_features(np.asarray(arrays["train.features"][eligible]))
    if method == "neighbor_vopt":
        features = local_means(worker.similarity(plan), features)
    score = PredictiveVariance(features)
    fixed_acquisition(ROOT, method, score.weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare","acquire","fit","collect"))
    p.add_argument("index", type=int, nargs="?")
    a = p.parse_args()
    native.ROOT = density.ROOT = ROOT
    native.METHODS = density.METHODS = METHODS
    if a.action == "prepare":
        native.prepare()
    elif a.action == "acquire":
        acquire(METHODS[a.index])
    elif a.action == "fit":
        density.fit(a.index)
    else:
        density.collect()
