"""Rebuild the entire selection on random smaller pools, including the neighbor graph."""
import sys
import numpy as np
import pandas as pd
from transfer_votes import PINS, load, HERE, membership, graph_basis, versions, pilot, fraction
from spread import bank_graph, RADII
from transfer_table import BANKS

SEEDS=range(101,106)
BUDGETS=range(100,1401,100)

def neighbors(x,k=48):
    # Cache enough ranked neighbors to filter exactly for every subset.
    n=len(x)
    answer=np.empty((n,k),np.int32)
    for start in range(0,n,256):
        sim=x[start:start+256]@x.T
        ii=np.arange(len(sim))
        sim[ii,ii+start]=-np.inf
        last=np.partition(sim,n-k,axis=1)[:,n-k]
        for j,row in enumerate(sim):
            above=np.flatnonzero(row>last[j])
            ties=np.flatnonzero(row==last[j])
            ids=np.r_[above,ties[:k-len(above)]]
            answer[start+j]=ids[np.lexsort((ids,-row[ids]))]
    return answer

def subset(near,rows):
    mapping=np.full(len(near),-1,int)
    mapping[rows]=np.arange(len(rows))
    rank=mapping[near[rows]]
    included=rank>=0
    # Fail closed if the cached list cannot supply all peers.
    assert included.sum(1).min()>=13
    return rank[included&(included.cumsum(axis=1)<=13)].reshape(len(rows),13)

def solve(g,near,classes,mutual=False):
    z,_,residual=graph_basis(near,classes)
    g.sort_indices()
    assert g.diagonal().all() and (g!=g.T).nnz==0 and residual<1e-5
    h,_=fraction.support(g,near)
    if mutual:h=h.minimum(h.T).tocsr()
    seq={'plain':pilot.pick(g,np.zeros(len(z),bool),np.ones(len(z),np.int64),1400)}
    for m,k in versions(g,h,z):
        seq[('mutual_' if mutual else 'cold_')+m]=fraction.lazy(k,np.array([],int),1400)
        if m=='source':break
    return seq

def run(b,mutual=False):
    tag='mutpool' if mutual else 'pool'
    if b in PINS:
        x,test,truth,eligible,y,g=load(b)
    else:
        x,_,g,eligible,y,test,truth=pilot.validated(b)
        x,test=pilot.unit(x),pilot.unit(test)
        g=bank_graph(b,g)
    labels=pilot.metadata('byol' if b in PINS else b)['annotations']
    assert set(labels)==set(y)
    near=neighbors(x)
    print(b,len(x),'neighborhoods',flush=True)
    records=[]
    orders={}
    for seed in SEEDS:
        pool=np.sort(np.random.default_rng(seed).choice(len(x),size=int(.8*len(x)),replace=False))
        seq=solve(g[pool][:,pool].tocsr(),subset(near,pool),50 if b=='imagenet50' else 100,mutual)
        if mutual:
            prior=np.load(HERE/f'pool_{b}.npz')
            np.testing.assert_array_equal(pool[seq['plain']],prior[f'{seed}_plain'])
        for m,ids in seq.items():
            assert len(np.unique(ids))==len(ids)==1400 and ids.min()>=0
            selected=pool[ids]
            orders[f'{seed}_{m}']=selected
            sim=test@x[selected].T
            for n in BUDGETS:
                pred=selected[sim[:,:n].argmax(1)]
                for c,v in y.items():
                    records.append(dict(bank=b,condition=c,pool_seed=seed,radius=RADII.get(b,.65),
                                 method=m,budget=n,one_nn=100*np.mean(v[pred]==truth),annotation_sha256=labels[c][1],
                                 membership_key=membership(eligible[selected[:n]],v[selected[:n]])))
        df=pd.DataFrame(records)
        print(b,seed,df.query("condition=='clean' and pool_seed==@seed").groupby('method').one_nn.mean().round(3).to_dict(),flush=True)
    df.to_csv(HERE/f'{tag}_{b}.csv',float_format='%.7f',index=False)
    np.savez_compressed(HERE/f'{tag}_{b}.npz',**orders)

def report(mutual=False):
    tag='mutpool' if mutual else 'pool'
    out=[]
    for b in BANKS:
        f=pd.read_csv(HERE/f'{tag}_{b}.csv')
        assert f.groupby('condition').annotation_sha256.nunique().eq(1).all()
        assert len(f)==(9 if b=='imagenet50' else 10)*5*3*14
        for c,g in f.groupby('condition'):
            t=g.pivot(index=['pool_seed','budget'],columns='method',values='one_nn')
            assert not t.isna().any().any() and list(t.index)==[(s,n) for s in SEEDS for n in BUDGETS]
            for m in (['mutual_source','mutual_spread'] if mutual else ['cold_source','cold_spread']):
                d=t[m]-t.plain
                gains=d.groupby(level='pool_seed').mean()
                a=d.groupby(level='budget').mean().round(6)
                out.append(dict(bank=b,condition=c,method=m,gain=d.mean(),positive_pools=gains.gt(0).sum(),
                           minimum=gains.min(),maximum=gains.max(),wins=a.gt(0).sum(),ties=a.eq(0).sum()))
    q=pd.DataFrame(out)
    q.to_csv(HERE/f'{tag}_results.csv',index=False,float_format='%.6f')
    print(q[q.condition.eq('clean')].round(3).to_string(index=False))

if __name__=='__main__':
    mutual='--mutual' in sys.argv
    for arg in sys.argv[1:]:
        if arg=='--mutual':continue
        if arg=='report':report(mutual)
        else:run(arg,mutual)
