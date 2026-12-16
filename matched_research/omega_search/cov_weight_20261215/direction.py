"""Ridge leverage as a target weight on three fixed greedy coverage objectives."""
import sys
from heapq import heapify,heappush,heappop
import numpy as np
import pandas as pd
from noise_transfer import FIXED,HERE,inputs,geometry,pilot
from coherence import agree,integer
from size_study import support,transition
from fraction import lazy
from support_mass import support as mass

PARENTS={'directed':'cold_source','mutual':'mutual_source','pc':'plain'}
def variants(parent):
    return ['ridge','reverse']+([] if parent=='pc' else ['scalar'])
METHODS={p+'_'+w:p for p in PARENTS for w in variants(p)}

def leverage(z,ids):
    s=z[ids]
    a=np.eye(z.shape[1])+s.T@s
    return np.clip(np.einsum('ij,ij->i',z@np.linalg.inv(a),z,optimize=False),0.,1.)

def demand(z,ids,rule):
    if rule=='scalar':return 1/(1+mass(z,ids))
    if rule=='ridge':return leverage(z,ids)
    if rule=='reverse':return 2-leverage(z,ids)
    raise ValueError(rule)

def weighted(k,z,rule,first,limit=2000,batch=100,weight_fn=demand):
    # A fixed nonnegative weight within each batch preserves submodularity.
    # Rebuild bounds at the batch boundary so even increasing weights are safe.
    n=k.shape[0]
    assert k.has_canonical_format and (k.data>=0).all() and np.issubdtype(k.dtype,np.integer)
    covered=np.zeros(n,np.int64)
    active=np.ones(n,bool)
    ids=list(first)
    def take(i):
        sl=slice(*k.indptr[i:i+2])
        ix=k.indices[sl]
        covered[ix]=np.maximum(covered[ix],k.data[sl])
        active[i]=False
    for i in first:take(i)
    if z is not None:z=z.astype(np.float64,copy=False)
    while len(ids)<limit:
        w=np.rint(1e5*weight_fn(z,np.asarray(ids,dtype=int),rule)).astype(np.int64)
        assert w.min()>=0
        # The current exact gain is an upper bound until the next weight update.
        bound=np.zeros(n,np.int64)
        for j in range(0,n,4096):
            end=min(n,j+4096)
            start=k.indptr[j]
            sl=slice(start,k.indptr[end])
            ix=k.indices[sl]
            vals=np.maximum(0,k.data[sl]-covered[ix])*w[ix]
            prefix=np.r_[np.int64(0),np.cumsum(vals)]
            bound[j:end]=np.diff(prefix[k.indptr[j:end+1]-start])
        heap=[(-int(bound[i]),int(i),len(ids)) for i in np.flatnonzero(active)]
        heapify(heap)
        for step in range(len(ids),min(limit,len(ids)+batch)):
            while True:
                neg,i,stamp=heappop(heap)
                if step==stamp:break
                sl=slice(*k.indptr[i:i+2])
                ix=k.indices[sl]
                gain=int(np.maximum(0,k.data[sl]-covered[ix])@w[ix])
                assert 0<=gain<=-neg
                heappush(heap,(-gain,i,step))
            take(i)
            ids.append(i)
    return np.asarray(ids)

def kernels(g,near,z):
    a=agree(g,z)
    for name in ['directed','mutual']:
        k=integer(a@transition(support(near,name=='mutual')))
        k.sum_duplicates()
        yield name,k
    yield 'pc',g.astype(np.int32)

def evaluate(tag,b,paths,parents,x,test,truth,eligible,y,ann,radii=FIXED):
    rows=[]
    for m,ids in paths.items():
        parent=paths[parents.get(m,m)]
        assert len(np.unique(ids))==len(ids)==2000
        assert ids.min()>=0 and ids.max()<len(x)
        sim=test@x[ids].T
        for n in range(100,2001,100):
            owned=ids[sim[:,:n].argmax(1)]
            change=len(np.setdiff1d(ids[:n],parent[:n]))
            for c,v in y.items():
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,radius=radii[b]/1000,
                                 membership_key=pilot.membership(eligible[ids[:n]],v[ids[:n]]),changed=change,
                                 annotation_sha256=ann[c][1],one_nn=100*np.mean(v[owned]==truth)))
    np.savez_compressed(HERE/f'{tag}_{b}.npz',**paths)
    pd.DataFrame(rows).to_csv(HERE/f'{tag}_{b}.csv',index=False,float_format='%.7f')

def run(b):
    x,test,truth,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,_,base=geometry(b,x,frozen)
    archive=np.load(HERE/f'scale_{b}.npz')
    paths={}
    for name,k in kernels(g,near,z):
        ref=archive[f'{PARENTS[name]}_{FIXED[b]}']
        np.testing.assert_array_equal(base if name=='pc' else lazy(k,np.array([],int),2000),ref)
        paths[name]=ref
        for w in variants(name):
            paths[name+'_'+w]=weighted(k,z,w,ref[:100])
            print(b,name,w,'acquired',flush=True)
    evaluate('direction',b,paths,METHODS,x,test,truth,eligible,y,ann)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
