"""Pool perturbation test on the same 15 training subsets as the previous visual study."""
import sys
import hashlib
import numpy as np
import pandas as pd
import view_pools as vp
from view_split import split, centered, pilot, HERE
from mass_means_score import SUBKEY,stats

METHOD='visual_prediction'


def build(b):
    x,_,_,_,y,ball,_,_,_,_=vp.inputs(b)
    assert b in vp.BANKS and (b=='imagenet50' or 'cifar100n' in y)
    grid=list(vp.radii(b))
    mix=vp.mean_ball(vp.build(x,grid),[3,4,5],grid.index(vp.RADII[b])+1,ball)
    mix.data/=3
    near=vp.neighbors(x)
    for seed in vp.SEEDS:
        rows=vp.eligible_rows(len(x),seed)
        ng=vp.subset(near,rows)
        z,_,err=vp.graph_basis(ng,50 if b=='imagenet50' else 100)
        assert err<1.e-5
        g=mix[rows][:,rows].tocsr()
        g.sort_indices()
        _,k=next(vp.kernels(g,ng,z))
        z=np.ascontiguousarray(z,dtype=float)
        f=centered(x[rows])
        parent=np.load(HERE/f'view_pools_{b}_{seed}.npz')['instantf']
        np.testing.assert_array_equal(rows[vp.immediate(k,z,1400,features=f)],parent)
        v=pilot.unit(split(z,f)[1])
        a=rows[vp.immediate(k,z,1400,features=v)]
        assert len(a)==len(np.unique(a))==1400 and a[0]==parent[0]
        path=HERE/f'view_split_pool_{b}_{seed}.npy'
        if path.exists():np.testing.assert_array_equal(a,np.load(path))
        else:np.save(path,a)
        print(b,seed,'matched start and parent',len(np.setdiff1d(a,parent)),flush=True)


def lock():
    pairs={}
    manifest=[]
    for b in vp.BANKS:
        for seed in vp.SEEDS:
            a=np.load(HERE/f'view_split_pool_{b}_{seed}.npy')
            p=np.load(HERE/f'view_pools_{b}_{seed}.npz')['instantf']
            assert len(a)==len(np.unique(a))==1400 and p[0]==a[0]
            pairs[b,seed]={'instantf':p,METHOD:a}
            for m,q in pairs[b,seed].items():
                manifest.append(dict(bank=b,pool_seed=seed,method=m,digest=vp.sha(q)))
    data=pd.DataFrame(manifest).to_csv(index=False).encode()
    dest=HERE/'view_split_pool_lock.csv'
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())
    return pairs


def score():
    orders=lock()
    records=[]
    for b in vp.BANKS:
        x,test,truth,e,y,_,_,_,_,ann=vp.inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        for seed in vp.SEEDS:
            rows=vp.eligible_rows(len(x),seed)
            for m,a in orders[b,seed].items():
                assert np.isin(a,rows).all()
                sim=test@x[a].T
                for n in vp.BUDGETS:
                    nearest=a[sim[:,:n].argmax(1)]
                    for c,v in y.items():
                        records.append(dict(bank=b,condition=c,pool_seed=seed,method=m,budget=n,seed=0,
                            annotation_sha256=ann[c][1],membership_key=pilot.membership(e[a[:n]],v[a[:n]]),
                            one_nn=100*np.mean(v[nearest]==truth)))
    t=pd.DataFrame(records)
    old=pd.read_csv(HERE/'view_pools_trials.csv')
    same=t.merge(old,on=SUBKEY+['method','seed','membership_key','annotation_sha256'],validate='one_to_one')
    assert len(same)==2030 and len(t)==4060
    np.testing.assert_allclose(same.one_nn_x,same.one_nn_y,atol=1.e-6)
    q=t.pivot(index=SUBKEY,columns='method',values='one_nn').reset_index()
    q=q.merge(pd.read_csv(HERE/'mass_subsets_curves.csv'),on=SUBKEY,validate='one_to_one')
    assert len(q)==2030 and q.notna().all().all()
    records=[]
    for seed,g in q.groupby('pool_seed'):
        for row in stats(g,'1NN',[METHOD],['instantf','dimension','now3','balls','unit3'],[1400]):
            records.append(dict(row,pool_seed=seed))
    s=pd.DataFrame(records)
    t.to_csv(HERE/'view_split_pool_trials.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'view_split_pool_summary.csv',index=False,float_format='%.7f')
    print(s.query("condition=='clean'").groupby(['bank','reference']).agg(
        wins=('wins','sum'),pools=('mean_pp',lambda x:x.gt(0).sum()),mean=('mean_pp','mean')).round(3))


if __name__=='__main__':
    task=sys.argv[1]
    if task=='score':score()
    elif task=='lock':lock()
    else:build(task)
