"""Budget the votes one old labeled example can attract within a batch."""
import hashlib
import sys
from heapq import heapify, heappop, heappush

import numpy as np
import pandas as pd
from scipy import sparse

from revisit import BANKS, CONTROL, HERE, cases, sha, geometry, inputs, pilot, FIXED
from noise_transfer import target
import closer

METHODS = ['territory','inside']


def choose(g, edges, threshold, old, weights, owner, kind, count=100):
    if not len(old):
        return closer.choose(g, edges, threshold, old, weights, count)
    assert kind in METHODS+['uncapped']
    n = len(weights)
    a = (edges > threshold[g.indices])
    covered = np.zeros(n,bool)
    covered[old] = True
    w = weights.copy()
    w[old] = 0
    group = owner.copy()
    # Group len(old) has infinite credit for unrestricted targets.
    if kind == 'inside':
        group[~np.isfinite(threshold)] = len(old)
    if kind == 'uncapped':
        group[:] = len(old)
    ng = len(old)+1
    ew = np.where(a, w[g.indices], 0)
    # Thresholds and the per-region maxima are fixed for the duration of this batch.
    matrix = sparse.csr_matrix((ew, group[g.indices],g.indptr), shape=(n,ng), copy=True)
    matrix.sum_duplicates()
    credit = np.asarray(matrix.max(axis=0).toarray()).ravel()
    credit[-1] = w.sum()
    bound = np.add.reduceat(ew, g.indptr[:-1])
    selected = np.zeros(n,bool)
    selected[old] = True

    def queue():
        heap = [(-int(bound[i]),int(i),0) for i in np.flatnonzero(~selected)]
        heapify(heap)
        return heap

    heap = queue()
    picks = []
    fallback = False
    while len(picks) < count:
        last,i,stamp = heappop(heap)
        sl = slice(*g.indptr[i:i+2])
        targets = g.indices[sl]
        idx = targets[a[sl] & ~covered[targets]]
        mass = np.bincount(group[idx],weights=w[idx],minlength=ng).astype(np.int64)
        gain = int(np.minimum(mass,credit).sum())
        assert gain <= -last
        if gain < -last:
            heappush(heap,(-gain,i,len(picks)))
            continue
        if gain == 0:
            assert not fallback
            fallback = True
            w = (~covered).astype(np.int64)
            group[:] = ng-1
            credit[-1] = n
            bound = np.add.reduceat(np.where(a,w[g.indices],0),g.indptr[:-1])
            heap = queue()
            continue
        picks.append(i)
        selected[i] = True
        covered[idx] = True
        credit -= np.minimum(credit,mass)
    return np.array(picks)


def generate(b):
    x,_,_,_,y,frozen,_,near,_,ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,edges,parent = geometry(b,x,frozen)
    original = np.load(HERE/f'noise_fixed_{b}.npz')
    paths = {}
    pins = []
    for c in cases(b):
        for m in ['uncapped',*METHODS]:
            ids = pilot.order('pc_closer_disagreement',x,x,near,g,y[c],parent,edges,score=target,
                              choose=lambda *args:choose(*args,m))
            ref = original[c+'_disagreement']
            if m=='uncapped':
                np.testing.assert_array_equal(ids,ref)
            assert len(np.unique(ids))==len(ids)==2000
            paths[c+'_'+m] = ids
            pins.append(dict(bank=b,method=m,condition=c,radius=FIXED[b]/1000,seed=0,
                             order_digest=sha(ids),annotation_sha256=ann[c][1]))
            print(b,c,m,len(np.setdiff1d(ids[:1400],ref[:1400])),flush=True)
    np.savez_compressed(HERE/f'limit_orders_{b}.npz',**paths)
    pd.DataFrame(pins).to_csv(HERE/f'limit_pins_{b}.csv',index=False)


def lock():
    t = pd.concat([pd.read_csv(HERE/f'limit_pins_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(t)==24 and not t.duplicated(['bank','condition','method']).any()
    for r in t.itertuples():
        with np.load(HERE/f'limit_orders_{r.bank}.npz') as a:
            assert sha(a[r.condition+'_'+r.method])==r.order_digest
    out = t.to_csv(index=False).encode()
    p = HERE/'limit_lock.csv'
    if p.exists():
        assert p.read_bytes()==out
    else:
        p.write_bytes(out)
    print('Locked',len(t),hashlib.sha256(out).hexdigest())


if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':
            lock()
        else:
            generate(b)
