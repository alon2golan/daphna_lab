"""Can a fixed mean replace the participation ratio? Test on full and rebuilt pools."""
import sys
import hashlib
import numpy as np
import pandas as pd
import mass_balance as mb
import mass_shrink as ms
from mass_balance import HERE,ALL,BANKS,KEY,product,inputs,make_kernel,sha,immediate,pilot
from immediate_pool import SEEDS,BUDGETS,neighbors,subset,graph_basis,build,radii,mean_ball,kernels,RADII

RULES=['midpoint','geometric','harmonic']
HIST=['now3','dimension',*RULES]


def factors(z):
    e=product(z,np.ones(len(z)))*(z.shape[1]/len(z))
    assert np.isfinite(e).all() and e.min()>0
    return {'now3':None,'dimension':ms.multiplier(e,'dimension'),'midpoint':.5+.5/e,
            'geometric':1/np.sqrt(e),'harmonic':2/(1+e)}


def choose(k,z,limit):
    z=np.ascontiguousarray(z,dtype=float)
    return {m:immediate(k,z,limit=limit,source_scale=f) for m,f in factors(z).items()}


def full(b):
    x,_,_,_,y,ball,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    paths=choose(make_kernel(b,x,ball,near,z),z,2000)
    for m in HIST[:2]:
        np.testing.assert_array_equal(ms.history(b,m),paths[m])
    np.savez_compressed(HERE/f'mass_means_{b}.npz',**paths)
    print(b,'both full-pool parents reproduced',flush=True)


def smaller(b):
    x,_,_,_,y,ball,_,_,_,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    grid=list(radii(b))
    mix=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,ball)
    mix.data/=3
    near=neighbors(x)
    previous=np.load(HERE/f'immediate_pools_{b}.npz')
    paths={}
    for seed in SEEDS:
        rows=np.sort(np.random.default_rng(seed).choice(len(x),size=int(.8*len(x)),replace=False))
        ng=subset(near,rows)
        z,_,res=graph_basis(ng,50 if b=='imagenet50' else 100)
        assert res<1.e-5
        g=mix[rows][:,rows].tocsr()
        g.sort_indices()
        _,k=next(kernels(g,ng,z))
        for m,a in choose(k,z,1400).items():
            key=f'{seed}_{m}'
            paths[key]=rows[a]
            if m=='now3':np.testing.assert_array_equal(paths[key],previous[key])
        print(b,seed,'parent reproduced',flush=True)
    np.savez_compressed(HERE/f'mass_subsets_{b}.npz',**paths)


def lock(small):
    study='mass_subsets' if small else 'mass_means'
    records=[]
    for b in ALL:
        z=np.load(HERE/f'{study}_{b}.npz')
        for seed in SEEDS if small else [0]:
            for m in HIST:
                ids=z[f'{seed}_{m}' if small else m]
                assert len(ids)==len(np.unique(ids))==(1400 if small else 2000)
                records.append(dict(bank=b,pool_seed=seed,method=m,order_digest=sha(ids)))
    blob=pd.DataFrame(records).to_csv(index=False).encode()
    path=HERE/f'{study}_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,m):
    if m not in RULES:return ms.history(b,m)
    pins=pd.read_csv(HERE/'mass_means_lock.csv')
    ids=np.load(HERE/f'mass_means_{b}.npz')[m]
    assert sha(ids)==pins[pins.bank.eq(b)&pins.method.eq(m)].order_digest.item()
    return ids


screen=mb.Screen('mass_means',RULES,history)


if __name__=='__main__':
    task=sys.argv[1]
    if task in ('lock','small_lock'):lock(task=='small_lock')
    elif task=='valid':screen.run(True)
    elif task=='test':screen.run(False)
    elif task=='small':smaller(sys.argv[2])
    else:full(task)
