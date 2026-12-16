"""Three ways to combine the same graph overlaps in an otherwise fixed greedy rule."""
from heapq import heapify,heappop,heappush
import hashlib
import json
import sys
import numpy as np
import pandas as pd

from ball_repair import geometry,BANKS,FIXED,HERE,inputs,pilot,sha
from evidence import make_kernel
from angular import orders as angular_orders
import max_weight

RULES=['positive','poisson','independent','threshold']
KERNELS=['pc','mh','shared']


def poisson(m):
    return np.divide(-np.expm1(-m),m,out=np.ones_like(m,dtype=float),where=m>0)


class Count:
    def __init__(self,z,method):
        assert method in RULES
        self.z=np.ascontiguousarray(z,dtype='d')
        self.method=method
        self.state=np.ones(len(z)) if method=='independent' else np.zeros(len(z))
        self.weights=np.full(len(z),100000,np.int64)

    def update(self,i):
        p=np.clip(self.z@self.z[i],0.,1.)**2
        if self.method=='independent':
            self.state*=1-p
            w=self.state
        elif self.method=='threshold':
            np.maximum(self.state,p,out=self.state)
            w=1-self.state
        else:
            self.state+=p
            w=poisson(self.state) if self.method=='poisson' else 1./(1+self.state)
        # Independent survival can be much smaller than one quantization unit.
        new=100000*w if self.method=='independent' else np.rint(100000*w).astype(np.int64)
        assert np.all(new<=self.weights) and new.min()>=0
        self.weights=new
        return self.weights


def cover(k,z,method,start=(),limit=2000,count=None):
    assert k.has_canonical_format and k.data.min()>=0 and np.issubdtype(k.dtype,np.integer)
    n=len(z)
    if count is None:count=Count(z,method)
    seen=np.zeros(n,np.int64)
    free=np.ones(n,bool)
    def take(i):
        assert free[i]
        s=slice(*k.indptr[i:i+2])
        t=k.indices[s]
        seen[t]=np.maximum(seen[t],k.data[s])
        free[i]=False
        count.update(i)
    def gain(i):
        s=slice(*k.indptr[i:i+2])
        t=k.indices[s]
        return (np.maximum(0,k.data[s]-seen[t])@count.weights[t]).item()
    ids=list(start)
    for i in start:take(i)
    # The first heap entries are used as exact scores at step zero. A static
    # target prior may already be nonuniform before the first selection.
    top=k@count.weights
    heap=[(-int(top[i]),int(i),0) for i in np.flatnonzero(free)]
    heapify(heap)
    for tick in range(len(ids),limit):
        while True:
            neg,i,old=heappop(heap)
            if tick==old:break
            g=gain(i)
            assert 0<=g<=-neg
            heappush(heap,(-g,i,tick))
        assert neg<0
        take(i)
        ids.append(i)
    return np.asarray(ids)


def gaussian(b,z,m,first,count=None):
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    np.testing.assert_array_equal(first,np.load(cache/'first.npy'))
    engine=max_weight.Continuation(cache)
    if count is None:count=Count(z,m)
    ids=list(first)
    for i in ids:count.update(i)
    for _ in range(19):
        new,gain=engine.query(count.weights,100,decreasing_weights_after_pick=count.update)
        assert gain.min()>0
        ids.extend(new)
    return np.asarray(ids)


def run(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    g,_,base=geometry(b,x,frozen)
    k=make_kernel(b,x,frozen,near,z)
    old=angular_orders(b)['positive']
    direct=np.load(HERE/f'ball_repair_{b}.npz')
    np.testing.assert_array_equal(direct['pc_unit'],base)
    paths={}
    rows=[]
    for family in KERNELS:
        for m in RULES:
            if family=='pc':a=cover(g.astype(np.int32),z,m,base[:100])
            elif family=='mh':a=gaussian(b,z,m,direct['mh_unit'][:100])
            else:a=cover(k,z,m)
            parent=old if family=='shared' else direct[family+'_unit']
            if family=='shared':
                assert a[0]==parent[0]
                if m=='positive':np.testing.assert_array_equal(a,parent)
            else:np.testing.assert_array_equal(a[:100],parent[:100])
            assert len(a)==len(np.unique(a))==2000
            paths[family+'_'+m]=a
            rows.append(dict(bank=b,kernel=family,method=m,seed=0,order_digest=sha(a),
                             feature_sha256=pilot.metadata(b)['feature_sha256']))
            print(b,family,m,len(np.setdiff1d(a[:1400],parent[:1400])),flush=True)
        np.savez_compressed(HERE/f'cover_chance_{b}.npz',**paths)
    pd.DataFrame(rows).to_csv(HERE/f'cover_chance_{b}.csv',index=False)


def lock():
    t=pd.concat([pd.read_csv(HERE/f'cover_chance_{b}.csv') for b in BANKS])
    assert len(t)==36 and not t.duplicated(['bank','kernel','method']).any()
    for b in BANKS:
        a=np.load(HERE/f'cover_chance_{b}.npz')
        for r in t[t.bank.eq(b)].itertuples():
            assert r.order_digest==sha(a[r.kernel+'_'+r.method])
    blob=t.to_csv(index=False).encode()
    out=HERE/'cover_chance_lock.csv'
    if out.exists():assert out.read_bytes()==blob
    else:out.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
