"""Native MaxHerding study with label-independent predictive information weights."""
import argparse
from pathlib import Path
import numpy as np

import density
import native
from density import worker, Continuation
from design import PredictiveVariance, local_means

ROOT = native.PROJECTS / "cifar100_vopt_weights_20261203"
METHODS = ("linear_vopt", "neighbor_vopt")


def acquire(method):
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    features = worker.a.unit_features(np.asarray(arrays["train.features"][eligible]))
    matrix = worker.similarity(plan)
    if method == "neighbor_vopt":
        features = local_means(matrix, features)
    score = PredictiveVariance(features)
    cache = density.SPARSE / "cache"
    native_hash = worker.source.read(Path(plan["geometry"]) / "geometry.json")["files"]["rbf"]["sha256"]
    if worker.source.read(cache/"cache.json")["rbf_sha256"] != native_hash:
        raise ValueError("Sparse and native pools differ")
    state = Continuation(cache)
    selected = np.load(cache/"first.npy")
    with np.load(native.STOCK/"uniform/after_0000.npz") as f:
        np.testing.assert_array_equal(selected, f["local_indices"])
    for b in plan["budgets"][1:]:
        weights = score.weights(selected)
        query, gains = state.query(weights)
        if b == 200:
            actual, expected = worker.study.query(matrix, selected, weights)
            np.testing.assert_array_equal(query, actual)
            np.testing.assert_allclose(gains/(len(weights)-len(selected)), expected, rtol=2e-12, atol=1e-15)
        selected = np.r_[selected,query]
        if len(np.unique(selected)) != b:
            raise ValueError("Repeated or missing purchase")
        print(method,b,float(weights.min()),float(np.median(weights)),float(weights.max()),flush=True)
    worker.study.save_npz(ROOT/f"{method}.npz",local=selected,rows=eligible[selected])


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
