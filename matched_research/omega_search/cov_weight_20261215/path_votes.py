"""Measure shared votes changing only the covering ball."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from transfer_votes import PINS,load,peers,graph_basis,versions,pilot,membership,HERE,fraction
from nearest import CACHE
from spread import RADII, bank_graph
from fermat import lengths,paths,pick

def run(bank):
    if bank in PINS:
        x,test,truth,eligible,y,g=load(bank)
        orig=np.load(HERE/f'transfer_{bank}.npz')
        near=peers(x)
        z,_,_=graph_basis(near,100)
    else:
        x,near,g,eligible,y,test,truth=pilot.validated(bank)
        g=bank_graph(bank,g)
        x,test=pilot.unit(x),pilot.unit(test)
        orig=np.load(HERE/f'coherence_{bank}.npz')
        z=np.load(CACHE/f'basis_{bank}.npz')['z']
    g.sort_indices()
    annotations=pilot.metadata('byol' if bank in PINS else bank)['annotations']
    control=np.load(HERE/f'fermat_{bank}.npz')
    radius=RADII.get(bank,.65)
    scaled=lengths(x,g,radius)
    h,_=fraction.support(g,near)
    rows=[]
    orders={}
    for p in (1,3,2):
        a=g if p==1 else paths(g,scaled**p)
        if p>1:
            np.testing.assert_array_equal(pick(a,True),control[f'fermat{p}_self'])
            np.testing.assert_array_equal(pick(a,False),control[f'fermat{p}'])
        for m,k in versions(a,h,z):
            ids=fraction.lazy(k,np.array([],int),2000)
            if p==1:
                np.testing.assert_array_equal(ids,orig['cold_'+m])
            else:
                assert len(np.unique(ids))==len(ids)==2000
                name=f'path{p}_{m}'
                orders[name]=ids
                sim=test@x[ids].T
                for n in range(100,2001,100):
                    pred=ids[sim[:,:n].argmax(1)]
                    for c,v in y.items():
                        rows.append(dict(bank=bank,radius=radius,method=name,condition=c,budget=n,seed=0,
                                    annotation_sha256=annotations[c][1],membership_key=membership(eligible[ids[:n]],v[ids[:n]]),
                                    edges=a.nnz,one_nn=100*np.mean(v[pred]==truth)))
            if m=='source':break
        print(bank,p,'verified',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/f'path_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'path_{bank}.npz',**orders)
    print(df.query("condition=='clean' and budget<=1400").groupby('method').one_nn.mean().round(3),flush=True)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
