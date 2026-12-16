"""Rebuild both immediate selectors on the archived five 80% subsets per bank."""
import sys
import numpy as np
import pandas as pd
from direction_repeat import SEEDS,BUDGETS,neighbors,subset,graph_basis
from immediate import immediate,inputs,FIXED,HERE,RADII,build,radii,mean_ball,kernels
from direction import pilot,lazy,weighted

KEY=['bank','condition','pool_seed','budget']
def run(b):
    x,test,truth,eligible,y,anchor,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    prev=np.load(HERE/f'direction_pools_{b}.npz')
    grid=list(radii(b))
    mix=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,anchor)
    mix.data/=3
    near=neighbors(x)
    paths={}
    records=[]
    for seed in SEEDS:
        rows=np.sort(np.random.default_rng(seed).choice(len(x),size=int(.8*len(x)),replace=False))
        ng=subset(near,rows)
        z,_,res=graph_basis(ng,50 if b=='imagenet50' else 100)
        assert res<1e-5
        seq={}
        for tag,ball in [('now1',anchor),('now3',mix)]:
            g=ball[rows][:,rows].tocsr()
            g.sort_indices()
            _,k=next(kernels(g,ng,z))
            unit=lazy(k,np.array([],int),1400)
            if tag=='now1':
                np.testing.assert_array_equal(rows[unit],prev[f'{seed}_directed'])
            else:
                counts=g.copy()
                counts.data=np.rint(3*counts.data).astype(np.int32)
                seq['binary3']=lazy(counts,np.array([],int),1400)
                seq['unit3']=unit
                seq['batch3']=weighted(k,z,'scalar',unit[:100],limit=1400)
            seq[tag]=immediate(k,z,1400)
            assert seq[tag][0]==unit[0]
            del k
        for method,order in seq.items():
            assert len(order)==len(np.unique(order))==1400
            ids=rows[order]
            paths[f'{seed}_{method}']=ids
            sim=test@x[ids].T
            for n in BUDGETS:
                owned=ids[sim[:,:n].argmax(axis=1)]
                for c,v in y.items():
                    records.append(dict(bank=b,condition=c,pool_seed=seed,budget=n,method=method,
                                        annotation_sha256=ann[c][1],one_nn=100*np.mean(v[owned]==truth),
                                        membership_key=pilot.membership(eligible[ids[:n]],v[ids[:n]])))
        print(b,seed,'replayed',flush=True)
    pd.DataFrame(records).to_csv(HERE/f'immediate_pools_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'immediate_pools_{b}.npz',**paths)

def report():
    rows=[]
    for b in FIXED:
        new=pd.read_csv(HERE/f'immediate_pools_{b}.csv')
        old=pd.read_csv(HERE/f'direction_pools_{b}.csv')
        d=pd.concat([new,old],ignore_index=True)
        assert not d.duplicated(KEY+['method']).any() and d.groupby(KEY).annotation_sha256.nunique().eq(1).all()
        assert d.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        assert d.groupby(KEY).method.nunique().eq(9).all() and d.one_nn.between(0,100).all()
        rows.append(d.pivot(index=KEY,columns='method',values='one_nn').reset_index())
    a=pd.concat(rows,ignore_index=True)
    assert len(a)==49*14*5 and a.notna().all().all() and set(a.pool_seed)==set(SEEDS)
    a.to_csv(HERE/'immediate_pool.csv',index=False,float_format='%.7f')
    q=a.query('condition=="clean"')
    for tag in ['now1','now3']:
        d=q[tag]-q[['anchor_pc','fine_pc']+(['binary3'] if tag=='now3' else [])].max(axis=1)
        v=d.groupby([q.bank,q.pool_seed]).mean()
        print(tag,v.groupby(level=0).agg(['mean',lambda x:x.gt(0).sum()]).round(3))

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
