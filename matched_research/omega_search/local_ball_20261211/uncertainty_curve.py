"""Matched curvature ablation of radius_outer_bootstrap in split_rules."""
import importlib.util
from pathlib import Path

import numpy as np


def transform(u, shape):
    u = np.asarray(u, dtype=np.float64)
    if not np.all(np.isfinite(u)) or u.min() < -1.e-12 or u.max() > 1 + 1.e-12:
        raise ValueError("Expected bootstrap uncertainty probabilities")
    u = np.clip(u, 0, 1)
    if shape == "exp":
        return np.expm1(np.log(2) * u)
    if shape == "log":
        return np.log1p(u) / np.log(2)
    if shape == "linear":
        return u
    raise ValueError(shape)


def acquire_curve(matrix, graph, cache_dir, shape, first, oracle, max_budget=1400):
    from split_rules import batch_weight
    from weights import target_weights

    if max_budget < 100 or max_budget % 100 or max_budget > len(matrix):
        raise ValueError("Invalid budget for batches of 100")
    spec = importlib.util.spec_from_file_location("curve_probcover",
        Path("/cs/labs/daphna/tomn/projects/cifar100_probcover_all_20261202/run.py"))
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    published, weighted = pc.selectors()
    coo = graph.tocoo()
    edges = np.stack([coo.row, coo.col])
    selected = np.asarray(first, dtype=int).copy()
    np.testing.assert_array_equal(selected, pc.query(published, None, edges, np.empty(0, int), np.ones(len(matrix))))
    known = np.asarray(oracle(selected))
    for budget in range(200, max_budget + 1, 100):
        u = target_weights(matrix, selected, known, "bootstrap") - 1
        w = batch_weight("radius_outer_bootstrap", graph, selected, None, transform(u, shape))
        if not np.isfinite(w).all() or w.min() < 0:
            raise ValueError("Invalid target weights")
        picks = pc.query(published, weighted, edges, selected, w)
        selected = np.r_[selected, picks]
        if np.unique(selected).size != budget:
            raise ValueError("Invalid or duplicate acquisition")
        known = np.r_[known, oracle(picks)]
        print(shape, budget, flush=True)
    return selected, known
