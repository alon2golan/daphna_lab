"""Change only the first 100 images and initialize coverage with their actual scores."""
import sys
import numpy as np
import pandas as pd
from transfer_votes import PINS,load,peers,graph_basis,versions,pilot,membership,HERE,fraction
from nearest import CACHE
from spread import RADII, bank_graph


def starts(g,h,z,order,orig):
    for m,k in [('plain',g.astype(np.int32)), *selected_kernels(g,h,z)]:
        if m!='plain':
            np.testing.assert_array_equal(fraction.lazy(k,np.array([],int),2000),orig['cold_'+m])
        for p in (5,3):
            initial=order[f'fermat{p}_self'][:100]
            ids=fraction.lazy(k,initial,2000)
            assert len(np.unique(ids))==len(ids)==2000
            np.testing.assert_array_equal(ids[:100],initial)
            yield f'first{p}_{m}',ids


def selected_kernels(g,h,z):
    for m,k in versions(g,h,z):
        yield m,k
        if m=='source':break


def run(bank):
    if bank in PINS:
        x,test,truth,eligible,y,g=load(bank)
        orig=np.load(HERE/f'transfer_{bank}.npz')
        near=peers(x)
        z,_,_=graph_basis(near,100)
        np.savez(CACHE/f'first_basis_{bank}.npz',near=near,z=z)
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
    h,_=fraction.support(g,near)
    rows=[]
    orders={}
    for name,ids in starts(g,h,z,control,orig):
        orders[name]=ids
        sim=test@x[ids].T
        for n in range(100,2001,100):
            pred=ids[sim[:,:n].argmax(1)]
            for c,v in y.items():
                rows.append(dict(bank=bank,radius=radius,method=name,condition=c,budget=n,seed=0,
                            annotation_sha256=annotations[c][1],membership_key=membership(eligible[ids[:n]],v[ids[:n]]),
                            one_nn=100*np.mean(v[pred]==truth)))
        print(bank,name,'verified',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/f'first_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'first_{bank}.npz',**orders)
    print(df.query("condition=='clean' and budget<=1400").groupby('method').one_nn.mean().round(3),flush=True)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
