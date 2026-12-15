"""Compare two dynamic coverage weights in the same greedy selection."""
import sys
from heapq import heapify,heappush,heappop
import numpy as np
import pandas as pd
from spread import HERE, RADII, bank_graph, kernels

METHODS=('stop','remaining','binary')
def greedy(k,g,h,first,name,limit,trace=None):
    n=g.shape[0]
    active=np.ones(n,bool)
    covered=np.zeros(n,np.int32)
    seen=np.zeros(n,bool)
    p=h.T.tocsr().astype(np.float64)
    p.data/=np.repeat(np.diff(p.indptr),np.diff(p.indptr))
    mass=np.asarray(p.sum(0)).ravel()
    share=np.ones(n)
    def score(i):
        s=slice(*k.indptr[i:i+2])
        ids=k.indices[s]
        return int(np.maximum(k.data[s]-covered[ids],0).astype(np.int64) @ omega[ids])
    def take(i):
        active[i]=False
        r=slice(*k.indptr[i:i+2])
        j=k.indices[r]
        covered[j]=np.maximum(covered[j],k.data[r])
        a=g.indices[slice(*g.indptr[i:i+2])]
        a=a[~seen[a]]
        seen[a]=True
        if name=='stop':
            omega[a]=0
        elif len(a):
            part=p[a]
            ids=part.indices
            np.subtract.at(share,ids,part.data/mass[ids])
            omega[ids]=np.maximum(0,np.rint(share[ids]*100000)).astype(np.int64)
    omega=np.full(n,100000,np.int64)
    out=list(first)
    for i in first:take(i)
    bound=np.asarray(k.sum(axis=1)).ravel()
    heap=[(-int(bound[i])*100000,int(i),-1) for i in np.flatnonzero(active)]
    heapify(heap)
    for step in range(len(first),limit):
        while True:
            old,i,stamp=heappop(heap)
            if stamp==step:break
            gain=score(i)
            assert 0<=gain<=-old
            heappush(heap,(-gain,i,step))
        assert old<0
        if trace is not None:trace.append(-old)
        out.append(i)
        take(i)
    return np.array(out)

def run(bank):
    import pilot,fraction
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    _,f=next(kernels(g,h))
    parent=np.load(HERE/f'spread_{bank}.npz')['plain']
    np.testing.assert_array_equal(parent,pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000))
    orders={}
    x=pilot.unit(x)
    query=pilot.unit(test)
    meta=pilot.metadata(bank)
    rows=[]
    for m in METHODS:
        k=g.astype(np.int32) if m=='binary' else f
        ids=greedy(k,g,h,parent[:100],m,2000)
        assert len(np.unique(ids))==2000
        orders[m]=ids
        print(bank,m,'selected',flush=True)
        sim=query@x[ids].T
        closest={b:sim[:,:b].argmax(1) for b in range(100,2001,100)}
        for c,y in labels.items():
            for b,pos in closest.items():
                sel=ids[:b]
                rows.append(dict(method=m,bank=bank,condition=c,budget=b,seed=0,radius=RADII[bank],
                                 membership_key=pilot.membership(eligible[sel],y[sel]),
                                 annotation_sha256=meta['annotations'][c][1],changed=len(np.setdiff1d(sel,parent[:b])),
                                 one_nn=100*np.mean(y[sel[pos]]==truth)))
    np.savez_compressed(HERE/f'remaining_{bank}.npz',**orders)
    pd.DataFrame(rows).to_csv(HERE/f'remaining_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__':run(sys.argv[1])
