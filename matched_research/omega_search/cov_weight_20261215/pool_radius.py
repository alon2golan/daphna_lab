"""Freeze label-free graph selection and verify integrity before accessing any test scores."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from direction import HERE, inputs, kernels, weighted, lazy, pilot, support
from direction_anchor import RADII
from grid_validation import build,graph,radii
from noise_transfer import FIXED

NAMES=['volume','neighbors','proxy']
RULES=['binary','directed','scalar']
STEPS=range(100,1401,100)

def equal_volume(x,k):
    # Count unordered pairs below a pilot cutoff. A point pair is seen just once.
    n=len(x)
    assert 0<k<n-1
    m=(n*k+1)//2
    norm=np.sum(x*x,axis=1)
    a=[];b=[];ds=[]
    # Any upper cutoff that returns at least M pairs gives the exact same result.
    # Estimate it cheaply from a deterministic sample and expand if necessary.
    anchor=x[np.linspace(0,n-1,min(128,n),dtype=int)]
    dist=(anchor*anchor).sum(1)[:,None]+norm[None,:]-2*anchor@x.T
    cutoff=np.quantile(dist,min(1,(3*k+1)/n))+1e-5
    while True:
        for start in range(0,n,256):
            end=min(start+256,n)
            d=norm[start:end,None]+norm[None,start:]-2*(x[start:end]@x[start:].T)
            i,j=np.nonzero(d<=cutoff)
            keep=j>i
            i,j=i[keep],j[keep]
            ds.append(d[i,j])
            a.append(i+start);b.append(j+start)
        distances=np.concatenate(ds)
        if len(distances)>=m:break
        if cutoff>=5:raise ValueError('Invalid unit features')
        a.clear();b.clear();ds.clear()
        cutoff=min(5.,max(cutoff*1.07,cutoff+.01))
    edge=np.partition(distances,m-1)[m-1]
    mask=distances<=edge
    src=np.concatenate(a)[mask];dst=np.concatenate(b)[mask]
    h=sparse.csr_matrix((np.ones(len(src),bool),(src,dst)),shape=(n,n))
    h=(h+h.T+sparse.eye(n,format='csr',dtype=bool)).tocsr()
    h.sort_indices()
    assert h.nnz>=n*(k+1) and (h!=h.T).nnz==0
    return float(np.sqrt(max(0,edge))),h

def agreement_curve(x,z,order,batch=100,steps=14):
    n=len(x)
    sim=np.full(n,-np.inf)
    nearest=np.full(n,-1,int)
    ii=np.arange(n)
    ratings=[]
    for start in range(0,batch*steps,batch):
        ids=order[start:start+batch]
        d=x@x[ids].T
        d[ids,np.arange(batch)]=-np.inf
        index=d.argmax(axis=1)
        val=d[ii,index]
        improve=val>sim
        nearest[improve]=ids[index[improve]]
        sim[improve]=val[improve]
        assert (nearest!=ii).all() and nearest.min()>=0
        score=np.einsum('ij,ij->i',z,z[nearest])
        ratings.append(float(np.maximum(score,0).mean(dtype=float)))
    return np.asarray(ratings)

def choose_radius(b,x,z,old):
    curves=[]
    for r in radii(b):
        curve=agreement_curve(x,z,old[f'plain_{r}'])
        curves.append(dict(bank=b,radius=r,score=curve.mean(),**dict(zip(map(str,STEPS),curve))))
    trial=pd.DataFrame(curves).sort_values('radius')
    chosen=int(trial.loc[trial.score.idxmax(),'radius'])
    trial['chosen']=trial.radius.eq(chosen)
    trial.to_csv(HERE/f'pool_proxy_{b}.csv',index=False,float_format='%.12f')
    return chosen

def freeze(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    archive=np.load(HERE/f'scale_{b}.npz')
    r=choose_radius(b,x,z,archive)
    if r==RADII[b]:proxy=frozen
    else:
        grid=list(radii(b))
        proxy=graph(build(x,grid),grid.index(r)+1)
    vol,vol_graph=equal_volume(x,13)
    nb=support(near,False).T.tocsr()
    assert (np.asarray(nb.sum(axis=0)).ravel()==14).all()
    rows=[];paths={}
    for name,ball,delta in [('volume',vol_graph,vol),('neighbors',nb,None),('proxy',proxy,r/1000)]:
        ball.sort_indices()
        assert ball.has_canonical_format and ball.diagonal().all()
        _,k=next(kernels(ball,near,z))
        native=lazy(ball.astype(np.int32),np.array([],int),2000)
        shared=lazy(k,np.array([],int),2000)
        if name=='proxy':
            np.testing.assert_array_equal(native,archive[f'plain_{r}'])
            np.testing.assert_array_equal(shared,archive[f'cold_source_{r}'])
        scalar=weighted(k,z,'scalar',shared[:100])
        for method,ids in zip(RULES,[native,shared,scalar]):
            assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
            paths[name+'_'+method]=ids
            rows.append(dict(bank=b,geometry=name,method=method,radius=delta,edges=ball.nnz,
                             points=len(x),digest=sha(ids)))
        print(b,name,delta,'frozen',flush=True)
    np.savez_compressed(HERE/f'pool_radius_{b}.npz',**paths)
    pd.DataFrame(rows).to_csv(HERE/f'pool_choice_{b}.csv',index=False,float_format='%.12f')

def sha(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

def lock():
    table=pd.concat([pd.read_csv(HERE/f'pool_choice_{b}.csv') for b in FIXED],ignore_index=True)
    trials=pd.concat([pd.read_csv(HERE/f'pool_proxy_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(trials)==35 and trials.groupby('bank').chosen.sum().eq(1).all()
    assert len(table)==45 and not table.duplicated(['bank','geometry','method']).any()
    for b in FIXED:
        d=trials[trials.bank.eq(b)]
        assert d[d.chosen].radius.item()==d[d.score.eq(d.score.max())].radius.min()
        paths=np.load(HERE/f'pool_radius_{b}.npz')
        for g in NAMES:
            block=table[table.bank.eq(b)&table.geometry.eq(g)]
            if g=='proxy':np.testing.assert_allclose(block.radius,d[d.chosen].radius.item()/1000)
            for method in RULES:
                ids=paths[g+'_'+method]
                assert sha(ids)==block[block.method.eq(method)].digest.item()
            np.testing.assert_array_equal(paths[g+'_directed'][:100],paths[g+'_scalar'][:100])
    for name,data in [('pool_radius_lock',table),('pool_proxy_choices',trials)]:
        out=HERE/(name+'.csv')
        buf=data.to_csv(index=False,float_format='%.12f').encode()
        if out.exists():assert out.read_bytes()==buf
        else:out.write_bytes(buf)
        print(name,hashlib.sha256(buf).hexdigest())
    print(table[table.method=='binary'].pivot(index='bank',columns='geometry',values='radius').round(4))

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:freeze(b)
