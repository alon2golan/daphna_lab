"""Rebuild on 80% training pools and independently replay the locked validation radii."""
import sys
import numpy as np
import pandas as pd
from pool_check import SEEDS,BUDGETS,neighbors,subset,graph_basis
from grid_validation import build,graph,radii
from grid_eval import choices
from direction import HERE,FIXED,inputs,kernels,lazy,pilot,weighted,evaluate
from direction_anchor import OLD,RADII,METHODS
from noise_report import KEY

VALID={'byol':625,'moco':625,'simclr':650,'barlow':650,'imagenet50':850}
def changed_graph(b,x,r):
    grid=list(radii(b))
    return graph(build(x,grid),grid.index(r)+1)

def validate_byol():
    b='byol'
    x,test,truth,eligible,y,_,_,near,z,ann=inputs(b)
    g=changed_graph(b,x,VALID[b])
    old=np.load(HERE/f'scale_{b}.npz')
    paths={m:old[f'{k}_{VALID[b]}'] for m,k in OLD.items()}
    np.testing.assert_array_equal(pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000),paths['pc'])
    name,k=next(kernels(g,near,z))
    np.testing.assert_array_equal(lazy(k,np.array([],int),2000),paths[name])
    for m in METHODS:
        paths[m]=weighted(k,z,m.split('_')[1],paths[name][:100])
    evaluate('direction_valid',b,paths,METHODS,x,test,truth,eligible,y,ann,radii=VALID)

def validate():
    from direction_report import check
    from noise_report import controls
    audit=choices()
    assert audit[audit.chosen&audit.rule.eq('plain')].set_index('bank').radius.to_dict()==VALID
    fine=pd.read_csv(HERE/'direction_raw.csv')
    hist=pd.read_csv(HERE/'direction_anchor_raw.csv')
    data=[check('direction_valid','byol',METHODS,OLD,VALID)]
    for b in set(VALID)-{'byol'}:
        source=fine if VALID[b]==FIXED[b] else hist
        data.append(source[source.bank.eq(b)&source.method.isin([*OLD,*METHODS])])
    out=pd.concat(data,ignore_index=True).sort_values(KEY+['method'])
    assert len(out)==3920 and out.radius.eq(out.bank.map(VALID)/1000).all()
    wide=out.pivot(index=KEY,columns='method',values='one_nn')
    q=controls().merge(wide,on=KEY,validate='one_to_one')
    assert len(q)==980 and wide.notna().all().all()
    out.to_csv(HERE/'direction_valid_raw.csv',index=False,float_format='%.7f')
    for name in ['best3','combined']:
        clean=q[q.condition.eq('clean')&q.budget.le(1400)]
        d=clean[list(METHODS)].sub(clean[[name,'pc']].max(axis=1,skipna=False),axis=0).round(6)
        print(name,d.gt(0).groupby(clean.bank).sum().join(d.groupby(clean.bank).mean().add_suffix('_pp')).round(3).to_string())

def pool(b):
    x,test,truth,eligible,y,g,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    fine=g if RADII[b]==FIXED[b] else changed_graph(b,x,FIXED[b])
    old=np.load(HERE/f'pool_{b}.npz')
    paths={}
    records=[]
    near=neighbors(x)
    for seed in SEEDS:
        rows=np.sort(np.random.default_rng(seed).choice(len(x),size=int(.8*len(x)),replace=False))
        ng=subset(near,rows)
        z,_,res=graph_basis(ng,50 if b=='imagenet50' else 100)
        assert res<1e-5
        small=g[rows][:,rows].tocsr()
        small.sort_indices()
        _,k=next(kernels(small,ng,z))
        directed=lazy(k,np.array([],int),1400)
        seq={'directed':directed,'directed_scalar':weighted(k,z,'scalar',directed[:100],limit=1400)}
        for name,base in [('anchor_pc',g),('fine_pc',fine)]:
            ball=base[rows][:,rows].tocsr()
            ball.sort_indices()
            seq[name]=pilot.pick(ball,np.zeros(len(rows),bool),np.ones(len(rows),np.int64),1400)
        for m,archive in [('anchor_pc','plain'),('directed','cold_source')]:
            np.testing.assert_array_equal(rows[seq[m]],old[f'{seed}_{archive}'])
        for m,order in seq.items():
            assert len(order)==len(np.unique(order))==1400
            ids=rows[order]
            paths[f'{seed}_{m}']=ids
            sim=test@x[ids].T
            for n in BUDGETS:
                owned=ids[sim[:,:n].argmax(axis=1)]
                for c,v in y.items():
                    records.append(dict(bank=b,condition=c,pool_seed=seed,budget=n,method=m,
                                        annotation_sha256=ann[c][1],one_nn=100*np.mean(v[owned]==truth),
                                        membership_key=pilot.membership(eligible[ids[:n]],v[ids[:n]])))
        print(b,seed,'paired',flush=True)
    pd.DataFrame(records).to_csv(HERE/f'direction_pools_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'direction_pools_{b}.npz',**paths)

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='validation':
            validate_byol()
            validate()
        else:pool(b)
