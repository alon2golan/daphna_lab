"""Worst-case support for the leading class after unobserved labels arrive."""
import hashlib
from heapq import heapify,heappush,heappop
import sys
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,inputs,make_kernel,sha,cases
from class_predictability import loo

def acquire(k,z,ask,limit=2000,batch=100):
    z=np.ascontiguousarray(z,dtype=np.float64)
    n=len(z)
    assert k.has_canonical_format and (k.data>=0).all() and np.issubdtype(k.dtype,np.integer)
    assert k.shape==(n,n) and limit<=n
    cover=np.zeros(n,np.int64)
    open_mask=np.ones(n,bool)
    support=np.zeros((z.shape[1],n))
    picked=[]
    for start in range(0,limit,batch):
        if start:
            previous=np.array(picked[-batch:])
            v=ask(previous)
            assert v.shape==previous.shape and v.min()>=0 and v.max()<len(support)
            for i,c in zip(previous,v):
                support[c]+=np.square(z@z[i])
        total=support.max(axis=0)
        w=np.rint(100000/(1+total)).astype(np.int64)
        # A reservation can be released when votes disagree. Rebuild the heap then.
        bounds=np.zeros(n,np.int64)
        for j in range(0,n,4096):
            end=min(n,j+4096)
            offset=k.indptr[j]
            part=slice(offset,k.indptr[end])
            ix=k.indices[part]
            vals=np.maximum(0,k.data[part]-cover[ix])*w[ix]
            prefix=np.r_[np.int64(0),np.cumsum(vals)]
            bounds[j:end]=np.diff(prefix[k.indptr[j:end+1]-offset])
        queue=[(-int(bounds[i]),i,start) for i in np.flatnonzero(open_mask)]
        heapify(queue)
        for step in range(start,min(start+batch,limit)):
            while True:
                neg,i,t=heappop(queue)
                sl=slice(*k.indptr[i:i+2])
                ix=k.indices[sl]
                if t==step:break
                gain=int(np.maximum(k.data[sl]-cover[ix],0)@w[ix])
                assert 0<=gain<=-neg
                heappush(queue,(-gain,i,step))
            picked.append(i)
            open_mask[i]=False
            cover[ix]=np.maximum(cover[ix],k.data[sl])
            total+=np.square(z@z[i])
            w=np.rint(100000/(1+total)).astype(np.int64)
    return np.asarray(picked)

def run(b):
    x,_,_,_,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    control=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    orders={}
    records=[]
    for c in cases(b):
        first=control[:100]
        votes=loo(z,first,y[c][first]).sum()
        new=acquire(k,z,lambda ix:y[c][ix])
        np.testing.assert_array_equal(first,new[:100])
        assert len(np.unique(new))==2000 and 0<=new.min() and new.max()<len(x)
        for m,path in [('now3',control),('pending',new),('guard',new if votes>50 else control)]:
            orders[c+'_'+m]=path
            records.append(dict(bank=b,condition=c,method=m,seed=0,correct=votes,
                annotation_sha256=ann[c][1],order_digest=sha(path)))
        print(b,c,votes,len(np.setdiff1d(new[:1400],control[:1400])),flush=True)
    np.savez_compressed(HERE/f'pending_{b}.npz',**orders)
    pd.DataFrame(records).to_csv(HERE/f'pending_manifest_{b}.csv',index=False)

def lock():
    t=pd.concat([pd.read_csv(HERE/f'pending_manifest_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(t)==27 and t.groupby(['bank','condition']).method.nunique().eq(3).all()
    for b in FIXED:
        ids=np.load(HERE/f'pending_{b}.npz')
        for r in t[t.bank.eq(b)].itertuples():assert sha(ids[r.condition+'_'+r.method])==r.order_digest
    out=t.to_csv(index=False).encode()
    dest=HERE/'pending_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(t),hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:run(b)
