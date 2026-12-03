"""Select a native MaxHerding trajectory for a label-independent target weight."""
from pathlib import Path

import numpy as np

import density
import native
from density import Continuation, worker


def acquire(root, method, weights):
    plan = worker.checked_plan(root)
    eligible = np.load(root / "inputs/eligible.npy")
    cache = density.SPARSE / "cache"
    native_hash = worker.source.read(Path(plan["geometry"]) / "geometry.json")["files"]["rbf"]["sha256"]
    if worker.source.read(cache / "cache.json")["rbf_sha256"] != native_hash:
        raise ValueError("Sparse cache differs from native Gaussian similarities")
    state = Continuation(cache)
    first = np.load(cache / "first.npy")
    with np.load(native.STOCK / "uniform/after_0000.npz") as original:
        np.testing.assert_array_equal(first, original["local_indices"])
    selected = first.copy()
    for budget in plan["budgets"][1:]:
        omega = weights(selected)
        chosen, gains = state.query(omega)
        if budget == 200:
            ordered, dense_gains = worker.study.query(worker.similarity(plan), selected, omega)
            np.testing.assert_array_equal(chosen, ordered)
            np.testing.assert_allclose(gains / (len(omega) - len(selected)), dense_gains,
                                      rtol=2e-12, atol=1e-15)
        selected = np.r_[selected, chosen]
        if np.unique(selected).size != budget:
            raise ValueError("Repeated or missing purchases")
        print(method, budget, "targets with positive weight", np.count_nonzero(omega), flush=True)
    worker.study.save_npz(root / f"{method}.npz", local=selected, rows=eligible[selected])
