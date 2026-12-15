"""Fermat ProbCover on the same radius graphs and fixed condition vectors."""
from pathlib import Path
import ctypes as ct
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from transfer_votes import PINS,load,pilot,membership,HERE
from nearest import CACHE
from spread import RADII, bank_graph
from transfer_table import BANKS

POWERS=(2,3,5)
METHODS=['fermat'+str(p)+s for p in POWERS for s in ('','_self')]

def lengths(x,g,r):
    row=np.repeat(np.arange(len(x),dtype=np.int32),np.diff(g.indptr))
    length=np.empty(g.nnz)
    for start in range(0,g.nnz,2048):
        block=slice(start,start+2048)
        delta=x[row[block]].astype(float)-x[g.indices[block]]
        length[block]=np.linalg.norm(delta,axis=1)/r
    # Keep the pinned float32 edge decisions at the last few units of precision.
    assert length.max()<1.00001
    return np.minimum(length,1.)

def paths(g,w):
    func=ct.CDLL(str(CACHE/'fermat_paths.so')).fermat
    func.restype=ct.c_int64
    ivec=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
    dvec=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    func.argtypes=[ct.c_int,ivec,ivec,dvec,ct.c_int64,ivec,ivec]
    assert g.has_canonical_format and len(w)==g.nnz and w.min()>=0 and w.max()<=1
    n=g.shape[0]
    ptr=np.empty(n+1,dtype=np.int32)
    capacity=2*g.nnz
    while capacity<200_000_000:
        indices=np.empty(capacity,dtype=np.int32)
        size=func(n,g.indptr,g.indices,w,capacity,ptr,indices)
        if size>=0:
            ans=sparse.csr_matrix((np.ones(size,bool),indices[:size],ptr),shape=g.shape)
            ans.sort_indices()
            assert ans.has_canonical_format and (ans!=ans.T).nnz==0 and ans.multiply(g).nnz==g.nnz
            return ans
        capacity*=2
    raise MemoryError('Unexpectedly large reachability graph')

def pick(g,include_self):
    g=g.copy()
    if not include_self:
        g.setdiag(False)
        g.eliminate_zeros()
    available=np.ones(g.shape[0],bool)
    uncovered=np.ones(g.shape[0],bool)
    count=np.diff(g.indptr).copy()
    ids=[]
    for _ in range(2000):
        i=int(count.argmax())
        if count[i]==0:break
        assert available[i] and count[i]>0
        available[i]=False
        js=g.indices[slice(*g.indptr[i:i+2])]
        js=js[uncovered[js]]
        assert len(js)==count[i]
        uncovered[js]=False
        for j in js:
            count[g.indices[slice(*g.indptr[j:j+2])]]-=1
        count[i]=-1
        ids.append(i)
    return np.array(ids,dtype=int)

def run(bank):
    if bank in PINS:
        x,test,truth,eligible,y,g=load(bank)
        pc=np.load(HERE/f'transfer_{bank}.npz')['probcover']
    else:
        x,_,g,eligible,y,test,truth=pilot.validated(bank)
        g=bank_graph(bank,g)
        x,test=pilot.unit(x),pilot.unit(test)
        pc=np.load(HERE/f'spread_{bank}.npz')['plain']
    g.sort_indices()
    annotations=pilot.metadata('byol' if bank in PINS else bank)['annotations']
    radius=RADII.get(bank,.65)
    np.testing.assert_array_equal(pick(g,True),pc)
    lengths_scaled=lengths(x,g,radius)
    print(bank,'matched',g.nnz,flush=True)
    rows=[]
    orders={}
    for p in POWERS:
        h=paths(g,lengths_scaled**p)
        for self_vote in (False,True):
            name=f'fermat{p}'+('_self' if self_vote else '')
            ids=pick(h,self_vote)
            print(bank,name,h.nnz,len(ids),flush=True)
            assert len(ids)>=1400 and len(ids)==len(np.unique(ids))
            orders[name]=ids
            sim=test@x[ids].T
            for n in range(100,len(ids)+1,100):
                pred=ids[sim[:,:n].argmax(1)]
                for c,v in y.items():
                    rows.append(dict(bank=bank,radius=radius,method=name,condition=c,budget=n,seed=0,
                                annotation_sha256=annotations[c][1],membership_key=membership(eligible[ids[:n]],v[ids[:n]]),
                                edges=h.nnz,one_nn=100*np.mean(v[pred]==truth)))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/f'fermat_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'fermat_{bank}.npz',**orders)
    print(df.query("condition=='clean' and budget<=1400").groupby('method').one_nn.mean().round(3),flush=True)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
