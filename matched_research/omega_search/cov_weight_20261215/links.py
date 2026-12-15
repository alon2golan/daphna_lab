"""One change to the support of the row-normalized vote matrix."""
import sys
import numpy as np
import pandas as pd
from transfer_votes import PINS,load,versions,pilot,membership,HERE,fraction
from nearest import CACHE
from spread import RADII, bank_graph

def matrices(h):
    h=h.astype(bool).tocsr()
    yield 'original',h
    yield 'mutual',h.minimum(h.T).tocsr()
    yield 'either',h.maximum(h.T).tocsr()
    yield 'forward',h.T.tocsr()

def inputs(bank):
    if bank in PINS:
        x,test,truth,eligible,y,g=load(bank)
        orig=np.load(HERE/f'transfer_{bank}.npz')
        stored=np.load(CACHE/f'first_basis_{bank}.npz')
        near,z=stored['near'],stored['z']
    else:
        x,near,g,eligible,y,test,truth=pilot.validated(bank)
        g=bank_graph(bank,g)
        x,test=pilot.unit(x),pilot.unit(test)
        orig=np.load(HERE/f'coherence_{bank}.npz')
        z=np.load(CACHE/f'basis_{bank}.npz')['z']
    g.sort_indices()
    annotations=pilot.metadata('byol' if bank in PINS else bank)['annotations']
    return x,test,truth,eligible,y,g,orig,near,z,annotations

def evaluate(bank,meta,tag,orders):
    x,test,truth,eligible,y,g,orig,near,z,annotations=meta
    rows=[]
    for name,ids in orders.items():
        assert len(ids)==len(np.unique(ids))==2000
        sim=test@x[ids].T
        for n in range(100,2001,100):
            pred=ids[sim[:,:n].argmax(1)]
            for c,v in y.items():
                rows.append(dict(bank=bank,radius=RADII.get(bank,.65),method=name,condition=c,budget=n,seed=0,
                            annotation_sha256=annotations[c][1],membership_key=membership(eligible[ids[:n]],v[ids[:n]]),
                            one_nn=100*np.mean(v[pred]==truth)))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/f'{tag}_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'{tag}_{bank}.npz',**orders)
    print(df.query("condition=='clean' and budget<=1400").groupby('method').one_nn.mean().round(3),flush=True)

def run(bank):
    meta=inputs(bank)
    g,orig,near,z=meta[5:9]
    h,_=fraction.support(g,near)
    orders={}
    for mode,matrix in matrices(h):
        assert matrix.diagonal().all() and matrix.has_canonical_format
        for m,k in versions(g,matrix,z):
            ids=fraction.lazy(k,np.array([],int),2000)
            if mode=='original':np.testing.assert_array_equal(ids,orig['cold_'+m])
            else:orders[f'{mode}_{m}']=ids
            if m=='source':break
        print(bank,mode,'matched',flush=True)
    evaluate(bank,meta,'links',orders)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
