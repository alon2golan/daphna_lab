"""Estimate the quality of the training-only assignments under three additional criteria."""
import sys
import numpy as np
import pandas as pd
from pool_radius import HERE, FIXED, inputs, radii, STEPS
METHODS=['distance','consensus','rbf']

def score(x,z,near,order,steps=STEPS):
    n=len(x)
    norm=np.sum(x*x,axis=1)
    means=np.zeros_like(z)
    for col in near.T:means+=z[col]/near.shape[1]
    strength=np.sum(means**2,axis=1)
    ii=np.arange(n)
    sim=np.full(n,-np.inf)
    best=np.full(n,-1,int)
    prev=0
    result=[]
    for m in steps:
        ids=order[prev:m]
        prev=m
        d=x@x[ids].T
        d[ids,np.arange(len(ids))]=-np.inf
        col=d.argmax(1)
        val=d[ii,col]
        good=val>sim
        sim[good]=val[good]
        best[good]=ids[col[good]]
        assert best.min()>=0 and (best!=ii).all()
        kernel=np.exp(-np.maximum(0,norm+norm[best]-2*sim))
        align=np.maximum(0,np.einsum('ij,ij->i',z,z[best]))
        result.append([np.mean(v,dtype=float) for v in (align,align*kernel,align*strength[best],kernel)])
    return np.array(result)

def run(b):
    x,_,_,_,y,_,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    archive=np.load(HERE/f'scale_{b}.npz')
    old=pd.read_csv(HERE/f'pool_proxy_{b}.csv').set_index('radius')
    rows=[]
    for r in radii(b):
        values=score(x,z,near,archive[f'plain_{r}'])
        np.testing.assert_allclose(values[:,0],old.loc[r,list(map(str,STEPS))].astype(float),atol=1e-6)
        for method,curve in zip(METHODS,values.T[1:]):
            rows.append(dict(bank=b,geometry=method,radius=r,score=curve.mean(),**dict(zip(map(str,STEPS),curve))))
    t=pd.DataFrame(rows)
    t['chosen']=t.groupby('geometry').score.transform('max').eq(t.score)
    assert t.chosen.sum()==3
    t.to_csv(HERE/f'confidence_choice_{b}.csv',index=False,float_format='%.12f')
    print(b,t[t.chosen].set_index('geometry').radius.to_dict(),flush=True)

def decision():
    t=pd.concat([pd.read_csv(HERE/f'confidence_choice_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(t)==105 and t.groupby(['bank','geometry']).chosen.sum().eq(1).all()
    assert t.chosen.eq(t.groupby(['bank','geometry']).score.transform('max').eq(t.score)).all()
    return t

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
