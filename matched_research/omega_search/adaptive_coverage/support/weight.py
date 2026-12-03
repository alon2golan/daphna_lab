"""Residual neighborhood support, derived from bought observations only."""
import numpy as np
from scipy.sparse import csr_matrix


def radius_graph(edges, size):
    source, target = edges
    graph = csr_matrix((np.ones(len(source), dtype=np.int8), (source,target)), shape=(size,size))
    if graph.nnz != len(source) or not np.all(graph.diagonal()==1):
        raise ValueError("Expected unique radius edges with one self-edge per center")
    return graph


def target_weights(graph, purchased, observations, method, classes=100):
    rule = method.removeprefix("sqrt_")
    if rule not in ("uncovered_support", "vote_discount_support"):
        raise ValueError(method)
    if len(purchased)!=len(observations):
        raise ValueError("Each purchased center needs one observed annotation")
    covered = graph[purchased].tocoo()
    n = graph.shape[0]
    counts = np.bincount(covered.col, minlength=n)
    if rule == "uncovered_support":
        residual = (counts==0).astype(float)
        meta = {}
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
    omega = np.asarray(graph @ residual, dtype=float)
    if method.startswith("sqrt_"):
        omega = np.sqrt(omega)
    return (omega if np.any(omega>0) else np.ones(n)), meta
