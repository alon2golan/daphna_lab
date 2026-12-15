"""Single changes to the vote size or the first batch of Shared votes."""
import numpy as np
import pandas as pd
import pilot, fraction
from nearest import CACHE,cache,greedy
from spread import HERE, RADII,bank_graph,kernels
import sys

METHODS=['cold_spread','cold_equal','source','cold_source','nearest_source','target','nearest_target','coherent']
def agree(k,z):
    a=k.tocsr().astype(np.float32,copy=True)
    row=np.repeat(np.arange(len(z),dtype=np.int32),np.diff(a.indptr))
    for j in range(0,len(row),8192):
        w=slice(j,j+8192)
        a.data[w]*=np.maximum(0.,np.einsum('ij,ij->i',z[row[w]],z[a.indices[w]]))
    return a

def integer(k):
    a=k.copy().tocsr()
    a.data=np.rint(100000*a.data).astype(np.int32)
    a.eliminate_zeros()
    a.sort_indices()
    return a

def versions(g,h,z):
    p=h.T.tocsr().astype(np.float32)
    p.data/=np.repeat(np.diff(p.indptr),np.diff(p.indptr))
    f=(g@p).tocsr()
    yield 'spread',integer(f)
    q=agree(g,z)@p
    yield 'source',integer(q)
    yield 'target',integer(agree(f,z))
    w=(np.asarray(agree(h,z).sum(1)).ravel()-(z*z).sum(1))/(np.diff(h.indptr)-1)
    assert w.min()>-1e-5 and w.max()<=1.00001
    yield 'coherent',integer(f.multiply(np.clip(w,0,1)))
    mass=np.asarray(p.sum(0)).ravel()
    f.data/=mass[f.indices]
    yield 'equal',integer(f)

def run(bank):
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    x=pilot.unit(x)
    meta=pilot.metadata(bank)
    b=np.load(CACHE/f'basis_{bank}.npz')
    assert b['feature'].item()==meta['feature_sha256']
    z=b['z']
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    base=np.load(HERE/f'spread_{bank}.npz')
    parent=base['plain']
    e=cache(bank,x,parent[:100])
    rows=[]
    orders={}
    query=pilot.unit(test)
    for m,k in versions(g,h,z):
        warm=fraction.lazy(k,parent[:100],2000)
        if m in ['spread','equal']:
            np.testing.assert_array_equal(warm,base[m])
        else:orders[m]=warm
        if 'cold_'+m in METHODS:orders['cold_'+m]=fraction.lazy(k,np.array([],dtype=int),2000)
        if 'nearest_'+m in METHODS:orders['nearest_'+m]=greedy(k,e,parent[:100],2000)[0]
        print(bank,m,'selected',flush=True)
    assert set(orders)==set(METHODS)
    for m,ids in orders.items():
        assert len(np.unique(ids))==len(ids)==2000
        sim=query@x[ids].T
        for budget in range(100,2001,100):
            sel=ids[:budget]
            pos=sel[sim[:,:budget].argmax(1)]
            for c,y in labels.items():
                rows.append(dict(bank=bank,condition=c,budget=budget,seed=0,method=m,radius=RADII[bank],
                                changed=len(np.setdiff1d(sel,parent[:budget])),
                                annotation_sha256=meta['annotations'][c][1],membership_key=pilot.membership(eligible[sel],y[sel]),
                                one_nn=100*np.mean(y[pos]==truth)))
    np.savez_compressed(HERE/f'coherence_{bank}.npz',**orders)
    pd.DataFrame(rows).to_csv(HERE/f'coherence_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
