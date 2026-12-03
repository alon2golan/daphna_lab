"""Residual neighborhood support, derived from bought observations only."""
import numpy as np
from scipy.sparse import csr_matrix


def radius_graph(edges, size):
    source, target = edges
    graph = csr_matrix((np.ones(len(source), dtype=np.int8), (source,target)), shape=(size,size))
    if graph.nnz != len(source) or not np.all(graph.diagonal()==1):
        raise ValueError("Expected unique radius edges with one self-edge per center")
    return graph


def target_weights(graph, purchased, observations, method, classes=100, bootstrap=None):
    rule = method.removeprefix("sqrt_")
    mixtures = ("rival_mix_support", "half_mix_support")
    boosted = ("inner_bootstrap_support", "outer_bootstrap_support")
    if rule not in ("uncovered_support", "shared_uncovered_support", "vote_discount_support", *mixtures, *boosted):
        raise ValueError(method)
    if len(purchased)!=len(observations):
        raise ValueError("Each purchased center needs one observed annotation")
    covered = graph[purchased].tocoo()
    n = graph.shape[0]
    counts = np.bincount(covered.col, minlength=n)
    if rule in ("uncovered_support", "shared_uncovered_support", *boosted):
        residual = (counts==0).astype(float)
        meta = {}
        if rule == "shared_uncovered_support":
            meta["uncovered"] = int(residual.sum())
            residual /= graph.getnnz(axis=0)
        if rule in boosted:
            if bootstrap is None or bootstrap.shape!=(n,) or np.any((bootstrap<1)|(bootstrap>2+1e-12)) or not np.all(np.isfinite(bootstrap)):
                raise ValueError("Expected the original 1+u weight for each eligible image")
            if rule == "inner_bootstrap_support":
                residual *= bootstrap
    else:
        values = np.asarray(observations, dtype=np.int64)
        votes = np.bincount(covered.col.astype(np.int64)*classes + values[covered.row],
                            minlength=n*classes).reshape(n,classes)
        top = np.partition(votes, -2, axis=1)[:,-2:]
        margin = top[:,1] - top[:,0]
        pairs = int(counts @ (counts-1)) // 2
        same = int(np.sum(votes*(votes-1))) // 2
        conflicts = pairs - same
        discount = (1+conflicts)/(2+pairs)
        residual = discount ** margin
        meta = dict(discount=discount,pairs=pairs,conflicts=conflicts)
        if rule in mixtures:
            mix = 0.5
            if rule == "rival_mix_support":
                from rivals import count_pairs, overlapping_pairs, repeat_probability
                left, right = overlapping_pairs(graph, purchased)
                table, _ = count_pairs(left, right, values, classes)
                mix = repeat_probability(table)
            residual[counts>0] *= 1-mix
            meta["hard_share"] = mix
    omega = np.asarray(graph @ residual, dtype=float)
    if rule == "shared_uncovered_support":
        np.testing.assert_allclose(omega.sum(), meta["uncovered"], rtol=1e-12, atol=1e-12)
    if rule == "outer_bootstrap_support":
        omega *= bootstrap
    if method.startswith("sqrt_"):
        omega = np.sqrt(omega)
    return (omega if np.any(omega>0) else np.ones(n)), meta
