"""Select a fixed classifier on each disagreement using training-only cross-fitting."""
import hashlib
import numpy as np


def fold_ids(rows):
    return np.array([int.from_bytes(hashlib.sha256(str(int(i)).encode('ascii')).digest()[:8],'little')%5
                     for i in rows], dtype=np.int64)


def percentiles(reference, values):
    sorted_margin=np.sort(reference)
    return (np.searchsorted(sorted_margin,values,side='left')+np.searchsorted(sorted_margin,values,side='right'))/(2*len(reference))


def estimate(score, graph, prototype, observed):
    disagree=graph!=prototype
    graph_right=graph==observed
    proto_right=prototype==observed
    informative=int(np.sum(graph_right!=proto_right))
    constant_graph=bool(graph_right.sum()>proto_right.sum())
    if not informative:
        return 0.,constant_graph,0
    points=np.unique(score[disagree]);thresholds=np.unique(np.r_[-2.,0.,(points[:-1]+points[1:])/2,2.])
    gains=np.where(score[None,:]>=thresholds[:,None],graph_right[None,:],proto_right[None,:]).sum(axis=1)
    best=thresholds[gains==gains.max()]
    t=best[np.lexsort((best,np.abs(best)))[0]]
    return float(t),constant_graph,informative


def checks():
    np.testing.assert_array_equal(percentiles(np.array([1,1,2,3]),np.array([1,2.5,4])),[.25,.75,1.])
    scores=np.array([-.8,-.3,.2,.8]);graph=np.array([0,0,1,1]);proto=1-graph
    t,choose,n=estimate(scores,graph,proto,np.array([1,1,1,1]));assert t==0. and not choose and n==4
    t,choose,n=estimate(scores,graph,proto,np.full(4,7));assert t==0. and not choose and n==0
    t,choose,n=estimate(scores,graph,proto,graph);assert t==-2. and choose and n==4
    idx=np.arange(100); assert set(fold_ids(idx))==set(range(5));np.testing.assert_array_equal(fold_ids(idx[::2]),fold_ids(idx)[::2])
