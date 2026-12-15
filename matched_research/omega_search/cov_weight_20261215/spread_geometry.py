"""Decompose the unrounded shared-vote objective on the actual training pools."""
import numpy as np
import pandas as pd
import pilot,fraction
from spread import HERE, RADII, bank_graph

def pieces(g,h,ids):
    p=h.T.tocsr().astype(np.float64)
    p.data/=np.repeat(np.diff(p.indptr),np.diff(p.indptr))
    covered=np.zeros(g.shape[0],bool)
    best=np.zeros(g.shape[0])
    for b in range(100,len(ids)+1,100):
        batch=g[ids[b-100:b]]
        covered[batch.indices]=True
        credit=(batch@p).max(axis=0).toarray().ravel()
        best=np.maximum(best,credit)
        total=covered@p
        assert np.all(best<=total+1e-10) and np.isclose(covered.sum(),total.sum())
        yield dict(budget=b,covered=100*covered.mean(),shared=100*best.mean(),
                   split_cost=100*(total-best).mean())

def measure(bank):
    _,near,g,*_=pilot.validated(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    orders=np.load(HERE/f'spread_{bank}.npz')
    for m in ('plain','spread'):
        for row in pieces(g,h,orders[m]):
            yield dict(**row,bank=bank,method=m,radius=RADII[bank])

if __name__=='__main__':
    z=pd.DataFrame(r for b in RADII for r in measure(b))
    t=z[z.budget.le(1400)].set_index(['bank','budget','method'])
    d=t.xs('spread',level='method')-t.xs('plain',level='method')
    print(d.groupby(level=0).mean().round(3))
    print(d.xs(1400,level='budget').round(3))
    z.to_csv(HERE/'spread_geometry.csv',index=False,float_format='%.8f')
