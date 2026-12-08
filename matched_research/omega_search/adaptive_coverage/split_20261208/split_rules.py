"""Two nested coverage objectives and two placements of labeled-data uncertainty."""
import importlib.util
from pathlib import Path

import numpy as np

METHODS = tuple(
    f"{family}_{suffix}"
    for family in ("gaussian", "radius")
    for suffix in ("count", "inner_bootstrap", "outer_bootstrap", "inner_lc5", "outer_lc5")
) + ("hybrid_inner_lc5", "hybrid_outer_lc5")

LITERAL_METHODS = tuple(f"literal_{s}" for s in ("count", "inner_bootstrap", "outer_bootstrap", "inner_lc5", "outer_lc5"))


def least_confidence(matrix, selected, observed):
    """One minus the greatest empirical class probability among five labeled neighbors."""
    n = matrix.shape[0]
    ans = np.empty(n)
    for offset in range(0, n, 512):
        block = slice(offset, min(offset + 512, n))
        scores = matrix[selected, block]
        nearest = np.argsort(-scores, axis=0, kind="stable")[:5]
        votes = observed[nearest]
        mode_count = np.maximum.reduce([(votes == row).sum(axis=0) for row in votes])
        ans[block] = 1 - mode_count / len(votes)
    return ans


def batch_weight(method, graph, selected, gaussian, u):
    family, variant = method.split("_", 1)
    b = 1 + u
    if family == "gaussian":
        # The current exact MaxHerding marginal of adding target j as a center.
        w = gaussian.marginal_scores(b if variant.startswith("inner") else np.ones_like(b))
    elif family == "literal":
        # graph entries here are K[j,t] on the original strict-radius neighbors.
        w = graph @ (b if variant.startswith("inner") else np.ones_like(b))
    else:
        opened = (graph[selected].getnnz(axis=0) == 0).astype(float)
        w = graph @ (opened * b if variant.startswith("inner") else opened)
    if variant.startswith("outer"):
        w *= b
    if not np.any(w):
        w.fill(1.)
    return w


def acquire(matrix, graph, cache_dir, method, first, oracle):
    """Return twenty batches, each chosen before observing its 100 labels."""
    from split_selector import Continuation
    from weights import target_weights

    if method not in METHODS + LITERAL_METHODS:
        raise ValueError(method)
    selected = np.asarray(first, dtype=int).copy()
    if selected.shape != (100,) or np.unique(selected).size != 100:
        raise ValueError("Expected exactly 100 distinct baseline indices")
    known = np.asarray(oracle(selected))
    if method.startswith("literal_"):
        # Read only existing radius edges from the full immutable kernel.
        graph = graph.astype(np.float64, copy=True)
        graph.data[:] = matrix[np.repeat(np.arange(len(matrix)), np.diff(graph.indptr)), graph.indices]
    gaussian = None
    if method.startswith("radius_"):
        path = Path("/cs/labs/daphna/tomn/projects/cifar100_probcover_all_20261202/run.py")
        spec = importlib.util.spec_from_file_location("split_probcover", path)
        pc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pc)
        published, weighted = pc.selectors()
        coo = graph.tocoo()
        edges = np.stack([coo.row, coo.col])
        np.testing.assert_array_equal(first, pc.query(published, None, edges, np.empty(0, int), np.ones(len(matrix))))
    else:
        gaussian = Continuation(cache_dir)
        np.testing.assert_array_equal(first, np.load(Path(cache_dir)/"first.npy"))
    for budget in range(200, 2001, 100):
        if method.endswith("lc5"):
            u = least_confidence(matrix, selected, known)
        elif method.endswith("bootstrap"):
            u = target_weights(matrix, selected, known, "bootstrap") - 1
        else:
            u = np.zeros(len(matrix))
        w = batch_weight(method, graph, selected, gaussian, u)
        if not np.isfinite(w).all() or w.min() < 0:
            raise ValueError("Invalid acquisition weights")
        if gaussian is None:
            picks = pc.query(published, weighted, edges, selected, w)
        else:
            picks, _ = gaussian.query(w)
        selected = np.r_[selected, picks]
        if np.unique(selected).size != budget:
            raise ValueError("Duplicate acquisition")
        known = np.r_[known, oracle(picks)]
        print(method, budget, flush=True)
    return selected, known
