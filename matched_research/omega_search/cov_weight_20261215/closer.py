"""A covered target votes only for candidates that can replace its nearest labeled image."""
from pathlib import Path
import numpy as np

PINS = {
    'byol':'0fe24edea07817768c8db233bd7b20bde4ae214d807ab31e1012dc0e719b6c6c',
    'simclr':'156433053ad0f537c0e9faaeffcc9f54b848c755e705c6f3b833fc4176a61819',
    'imagenet50':'c97e1854e18d6d6f7f19daedb868a3e859245f20d024f5419b22607826f82f08',
}


def distances(bank, graph, x):
    from pilot import digest
    # Values follow the (pinned) sorted, symmetric ball graph in CSR order.
    assert graph.has_canonical_format and graph.diagonal().all()
    path = Path('/private/tmp') / f'cov_edges_{bank}.npy'
    if not path.exists():
        row = np.repeat(np.arange(len(x)), np.diff(graph.indptr))
        out = np.empty(graph.nnz,np.float32)
        for start in range(0,graph.nnz,2048):
            s=slice(start,start+2048)
            out[s]=np.einsum('ij,ij->i',x[row[s]],x[graph.indices[s]],optimize=False)
        np.save(path,out)
    assert digest(path)==PINS[bank]
    return np.load(path,allow_pickle=False)


def update(g, sim, threshold, batch):
    for i in batch:
        s = slice(*g.indptr[i:i+2])
        jj=g.indices[s]
        threshold[jj]=np.maximum(threshold[jj],sim[s])


def choose(g, sim, threshold, labeled, w, count=100, guard=None):
    """Greedy weighted max cover on the directed in-ball, strictly-closer edges."""
    target=g.indices
    available=sim>threshold[target]
    covered=np.zeros(len(w),bool)
    covered[labeled]=True
    chosen=[]
    assert guard in (None,'outside','separated')
    blocked=np.isfinite(threshold) if guard else None
    def initial(weight):
        degree=np.add.reduceat(np.where(available,weight[target],0),g.indptr[:-1])
        degree[labeled]=-1
        degree[chosen]=-1
        if guard:degree[blocked]=-1
        return degree
    w=w.copy()
    w[covered]=0
    degree=initial(w)
    for _ in range(count):
        i=degree.argmax()
        if degree[i]<=0:
            w=(~covered).astype(np.int64)
            degree=initial(w)
            i=degree.argmax()
            assert degree[i]>0
        chosen.append(i)
        s=slice(*g.indptr[i:i+2])
        win=target[s][available[s]]
        win=win[~covered[win]]
        covered[win]=True
        for j in win:
            if w[j]:
                r=slice(*g.indptr[j:j+2])
                # Reverse incidence. The threshold belongs to the target, not the voter.
                degree[target[r][sim[r]>threshold[j]]] -= w[j]
        assert degree[i]==0
        degree[i]=-1
        if guard=='separated':
            blocked[target[s]]=True
            degree[target[s]]=-1
    return np.array(chosen)
