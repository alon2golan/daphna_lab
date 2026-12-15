"""A target weight in the original full Gaussian or binary ball kernel."""
import heapq
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spread import HERE,RADII,bank_graph,kernels

METHODS=['pc_possible','pc_attainable','mh_possible','mh_attainable']
class Weights:
    def __init__(self,f,denom,first):
        self.f=f
        self.denom=denom
        self.omega=np.ones(len(denom))
        for i in first:self.update(i)

    def update(self,i):
        s=slice(*self.f.indptr[i:i+2])
        j=self.f.indices[s]
        u=np.maximum(0.,1-self.f.data[s]/self.denom[j])
        self.omega[j]=np.minimum(self.omega[j],u)
        return self.omega

def pc(g,w,first,limit):
    avail=np.ones(g.shape[0],bool)
    open_mask=avail.copy()
    open_mask[g[first].indices]=False
    avail[first]=False
    heap=[(-int(g.indptr[i+1]-g.indptr[i]),int(i),-1) for i in np.flatnonzero(avail)]
    heapq.heapify(heap)
    out=list(first)
    for step in range(len(first),limit):
        while True:
            old,i,stamp=heapq.heappop(heap)
            j=g.indices[slice(*g.indptr[i:i+2])]
            if stamp==step:break
            current=w.omega[j[open_mask[j]]].sum()
            assert 0<=current<=-old+1e-9
            heapq.heappush(heap,(-current,i,step))
        assert old<0
        out.append(i)
        open_mask[j]=False
        w.update(i)
    return np.array(out)

def run(bank):
    import pilot,fraction,max_weight
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    _,f=next(kernels(g,h))
    f.sort_indices()
    assert f.has_canonical_format
    p=h.T.tocsr().astype(np.float32)
    p.data/=np.repeat(np.asarray(p.sum(1)).ravel(),np.diff(p.indptr))
    mass=np.rint(100000*np.asarray(p.sum(0)).ravel()).astype(np.int32)
    possible=f.max(0).toarray().ravel()
    assert possible.min()>0 and np.all(possible<=mass+1)
    originals={'pc':np.load(HERE/f'spread_{bank}.npz')['plain'],
               'mh':np.load(pilot.ABL/'long_grid/orders'/bank/'maxherding.npz')['ids'][:2000]}
    cache=max_weight.CACHE/bank
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[bank]
    np.testing.assert_array_equal(np.load(cache/'first.npy'),originals['mh'][:100])
    np.testing.assert_array_equal(originals['mh'],np.load(HERE/bank/'orders/clean/mh_unit.npz')['local'])
    x=pilot.unit(x)
    test=pilot.unit(test)
    meta=pilot.metadata(bank)
    rows=[]
    orders={}
    for name in METHODS:
        parent=originals[name[:2]]
        first=parent[:100]
        w=Weights(f,possible if name.endswith('attainable') else mass,first)
        if name.startswith('pc'):
            ids=pc(g,w,first,2000)
        else:
            greedy=max_weight.Continuation(cache)
            picks,gains=greedy.query(w.omega,batch=1900,decreasing_weights_after_pick=w.update)
            assert min(gains)>0
            ids=np.r_[first,picks]
        assert len(np.unique(ids))==2000
        orders[name]=ids
        print(bank,name,'selected',flush=True)
        sim=test @ x[ids].T
        for b in range(100,2001,100):
            pos=sim[:,:b].argmax(1)
            sel=ids[:b]
            for c,y in labels.items():
                rows.append(dict(method=name,bank=bank,condition=c,budget=b,seed=0,radius=RADII[bank],
                         membership_key=pilot.membership(eligible[sel],y[sel]),
                         annotation_sha256=meta['annotations'][c][1],changed=len(np.setdiff1d(sel,parent[:b])),
                         one_nn=100*np.mean(y[sel[pos]]==truth)))
    np.savez_compressed(HERE/f'shortfall_{bank}.npz',**orders)
    pd.DataFrame(rows).to_csv(HERE/f'shortfall_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__':run(sys.argv[1])
