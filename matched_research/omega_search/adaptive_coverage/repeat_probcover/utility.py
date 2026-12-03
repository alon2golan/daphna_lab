"""Greedy repeat coverage on the released directed ProbCover graph."""
import numpy as np


def estimate_discount(graph, purchased, observed, classes=100):
    """Every purchased pair shared by k target balls contributes k pairs."""
    edges=graph[purchased].tocoo()
    count=np.bincount(edges.col,minlength=graph.shape[1])
    hist=np.bincount(edges.col.astype(np.int64)*classes+observed[edges.row],
                     minlength=len(count)*classes).reshape(len(count),classes)
    pairs=int(count @ (count-1))//2
    same=int(np.sum(hist*(hist-1)))//2
    conflicts=pairs-same
    return (conflicts+1)/(pairs+2),pairs,conflicts


def select(graph, counts, unavailable, discount, batch=100):
    if not 0 <= discount < 1:
        raise ValueError('Coverage discount must be in [0,1)')
    chosen=[]
    remaining_value=np.power(discount,counts)
    for _ in range(batch):
        scores=graph @ remaining_value
        scores[unavailable]=-np.inf
        i=int(np.argmax(scores))
        unavailable[i]=True
        chosen.append(i)
        targets=graph.indices[graph.indptr[i]:graph.indptr[i+1]]
        counts[targets]+=1
        remaining_value[targets]=np.power(discount,counts[targets])
    return np.array(chosen,dtype=np.int64)


def symmetric_error_rate(disagreement, classes=100):
    """Invert pair disagreement when both labels come from one class with independent symmetric errors."""
    return ((classes-1)/classes) * (1-np.sqrt(max(0.,1-classes*disagreement/(classes-1))))
