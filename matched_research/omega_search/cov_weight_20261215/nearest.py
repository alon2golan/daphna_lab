"""Changing the winning center in the shared-credit coverage objective."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import sys
import pilot,fraction
from spread import RADII,HERE,bank_graph,kernels

METHODS=['plain','spread','equal','direct']
CACHE=Path('/private/tmp/cov-nearest-from-pc-20261216')

def build(x,first):
    n=len(x)
    current=x @ x[first].T
    owners=current.argmax(axis=1)
    cutoff=current.max(axis=1)
    cols=[]
    sims=[]
    pointers=[0]
    for start in range(0,n,256):
        ss=slice(start,start+256)
        v=x[ss]@x.T
        mask=v>cutoff[ss,None]
        mask[:,first]=False
        i,j=np.nonzero(mask)
        cols.append(j.astype(np.int32))
        sims.append(v[i,j])
        pointers.extend(pointers[-1]+np.cumsum(mask.sum(1)))
    return np.array(pointers,np.int64),np.concatenate(cols),np.concatenate(sims),first[owners]

def cache(bank,x,first):
    file=CACHE/(bank+'.npz')
    if not file.exists():
        CACHE.mkdir(exist_ok=True)
        a=build(x,first)
        np.savez(file,ptr=a[0],ids=a[1],sim=a[2],owners=a[3],first=first,feature=pilot.metadata(bank)['feature_sha256'])
    with np.load(file) as z:
        np.testing.assert_array_equal(z['first'],first)
        assert z['feature'].item()==pilot.metadata(bank)['feature_sha256']
        a=tuple(z[q] for q in ['ptr','ids','sim','owners'])
    assert len(a[1])==len(a[2])==a[0][-1]
    print(bank,len(a[1]),'improving edges',flush=True)
    return a

if __name__=='__main__' and sys.argv[1]=='cache':
    for b in sys.argv[2:]:
        x,*_=pilot.validated(b)
        first=np.load(HERE/f'spread_{b}.npz')['plain'][:100]
        cache(b,pilot.unit(x),first)


def greedy(f,edges,first,limit,check=False,embedding=None,variant=0):
    import ctypes as ct
    from numpy.ctypeslib import ndpointer
    f=f.T.tocsr()
    f.sum_duplicates()
    f.sort_indices()
    ptr,ids,sim,owner=edges
    n=f.shape[0]
    assert f.shape==(n,n) and f.data.min()>=0 and f.data.max()<2**31
    assert len(ptr)==n+1 and len(ids)==len(sim)==ptr[-1] and ptr[0]==0 and np.all(np.diff(ptr)>=0)
    assert len(owner)==n and len(first)==len(np.unique(first))
    assert ids.min()>=0 and ids.max()<n and np.isin(owner,first).all()
    assert first.min()>=0 and first.max()<n and 0<len(first)<limit<=n
    assert f.has_canonical_format and f.nnz<2**31
    out=np.empty(limit,np.int32)
    out[:len(first)]=first
    history=np.empty(limit-len(first),np.int64)
    assert not check or len(history)*n<=10**7
    full=np.empty((len(history),n),np.int64) if check else None
    func=ct.CDLL(str(CACHE/'nearest_gain.so')).nearest_gain
    q=ndpointer(np.int64,ndim=1,flags='C_CONTIGUOUS')
    i=ndpointer(np.int32,ndim=1,flags='C_CONTIGUOUS')
    a=ndpointer(np.float32,ndim=1,flags='C_CONTIGUOUS')
    func.argtypes=[ct.c_int]*3+[q,i,a,i,i,i,i,i,q,ct.c_void_p]
    func.argtypes=[*func.argtypes,ct.c_void_p,ct.c_int,ct.c_int]
    if embedding is not None:
        embedding=np.ascontiguousarray(embedding,np.float32)
        assert embedding.ndim==2 and len(embedding)==n and 1<=variant<=4
        assert np.isfinite(embedding).all() and f.data.max()<=1
    else:
        assert variant==0
    func.restype=ct.c_int
    code=func(n,len(first),limit,ptr,ids,sim,np.asarray(owner,np.int32),f.indptr,f.indices,
              f.data.astype(np.int32,copy=False),out,history,None if full is None else full.ctypes.data,
              None if embedding is None else embedding.ctypes.data,0 if embedding is None else embedding.shape[1],variant)
    assert code==0 and len(set(out))==len(out)
    return out,history,full


def run(bank):
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    x=pilot.unit(x)
    queries=pilot.unit(test)
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    meta=pilot.metadata(bank)
    plain=np.load(HERE/f'spread_{bank}.npz')['plain']
    edges=cache(bank,x,plain[:100])
    def versions():
        yield 'plain',g.astype(np.int32)
        for m,k in kernels(g,h):
            if m in METHODS: yield m,k
    out={}
    rows=[]
    for m,k in versions():
        ids,gains,_=greedy(k,edges,plain[:100],2000)
        if m=='plain':np.testing.assert_array_equal(ids,plain)
        out[m]=ids
        out[m+'_gain']=gains
        print(bank,m,'zero or negative choices',(gains<=0).sum(),flush=True)
        sim=queries@x[ids].T
        for b in range(100,2001,100):
            hids=ids[:b]
            pos=hids[sim[:,:b].argmax(1)]
            for c,y in labels.items():
                rows.append(dict(bank=bank,condition=c,method='nearest_'+m,budget=b,radius=RADII[bank],
                             annotation_sha256=meta['annotations'][c][1],seed=0,
                             membership_key=pilot.membership(eligible[hids],y[hids]),one_nn=100*np.mean(y[pos]==truth)))
    np.savez_compressed(HERE/f'nearest_{bank}.npz',**out)
    pd.DataFrame(rows).to_csv(HERE/f'nearest_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__' and sys.argv[1]!='cache':
    for bank in sys.argv[1:]:run(bank)
