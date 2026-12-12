"""Nested deterministic spherical two-means and exact integrated occupancy."""
import heapq
import numpy as np


def bisection(x, ids):
    rows = x[ids]
    mean = rows.mean(axis=0, dtype=np.float64)
    a = int(np.argmin(rows @ mean))
    b = int(np.argmin(rows @ rows[a].astype(np.float64)))
    init = sorted((a,b))
    centers = rows[init].astype(np.float64)
    old = None
    for step in range(100):
        choice = rows @ (centers[1] - centers[0]) > 0
        if choice.all() or not choice.any():
            half = len(ids)//2
            return (ids[:half],ids[half:]), step+1, "degenerate"
        if old is not None and np.array_equal(old,choice):
            return (ids[~choice],ids[choice]), step+1, "converged"
        old = choice
        centers = np.stack([rows[~choice].mean(axis=0,dtype=np.float64), rows[choice].mean(axis=0,dtype=np.float64)])
        norm = np.linalg.norm(centers,axis=1,keepdims=True)
        if (norm==0).any():
            return (ids[~choice],ids[choice]), step+1, "zero_mean"
        centers /= norm
    return (ids[~choice],ids[choice]), 100, "iteration_limit"


def tree(x, maximum=1400):
    x = np.asarray(x,dtype=np.float64)
    norms = np.linalg.norm(x,axis=1,keepdims=True)
    assert maximum<=len(x) and (norms>0).all()
    x /= norms
    n = len(x); nodes = 2*maximum-1
    parent = np.full(nodes,-1,int)
    until = np.full(nodes,maximum,int)
    children = np.full((nodes,2),-1,int)
    leaves = {0:np.arange(n)}
    heap = [(-n,0,0)]
    tally = {}
    for k in range(2,maximum+1):
        _,_,node = heapq.heappop(heap)
        parts,count,why = bisection(x,leaves.pop(node))
        tally[why] = tally.get(why,0) + 1
        until[node] = k-1
        for side, chunk in enumerate(parts):
            index = 2*k-3+side
            parent[index] = node
            children[node,side] = index
            leaves[index] = chunk
            heapq.heappush(heap,(-len(chunk),int(chunk[0]),index))
    target_leaf = np.full(n,-1,int)
    lo=np.empty(nodes,int); hi=np.empty(nodes,int)
    groups=[]
    def traverse(node,start):
        lo[node] = start
        if children[node,0] < 0:
            ids=leaves[node]
            target_leaf[ids]=node
            groups.append(ids)
            end=start+len(ids)
        else:
            mid=traverse(children[node,0],start)
            end=traverse(children[node,1],mid)
        hi[node]=end
        return end
    assert traverse(0,0)==n and (target_leaf>=0).all()
    order=np.concatenate(groups)
    return dict(parent=parent, until=until, lo=lo, hi=hi, order=order, target_leaf=target_leaf),tally


class Occupancy:
    def __init__(self, tree, classes):
        self.t=tree
        self.classes=classes
        self.seen=np.zeros(len(tree["parent"]),bool)
        self.through=np.zeros(len(tree["order"]),dtype=int)
        self.maximum=int(tree["until"].max())

    def add(self, chosen):
        t=self.t; path=[]
        node=t["target_leaf"][chosen]
        while node>=0 and not self.seen[node]:
            path.append(node)
            self.seen[node]=True
            node=t["parent"][node]
        for node in reversed(path):
            ids=t["order"][t["lo"][node]:t["hi"][node]]
            self.through[ids]=t["until"][node]

    def weights(self, end, mode):
        t=self.through;c=self.classes
        if mode=="unit": return np.ones(len(t))
        assert c<=end
        if mode=="single":
            return 1.+(t<int(np.sqrt(c*(end+1))))
        lookup=1.+np.clip(np.log((end+1)/np.maximum(c,np.arange(self.maximum+1)+1))/np.log((end+1)/c),0,1)
        lookup[:c]=2.
        lookup[end:]=1.
        return lookup[t]
