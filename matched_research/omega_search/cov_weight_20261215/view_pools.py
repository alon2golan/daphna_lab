"""Rebuild the volume-weighted mix and both exact parents on 15 training pools."""
import hashlib
import sys

import numpy as np
import pandas as pd

from mass_means import (BANKS, HERE, SEEDS, BUDGETS, inputs, sha, immediate, pilot,
                        product, build, radii, mean_ball, kernels, RADII, graph_basis, neighbors, subset)
from mass_means_score import SUBKEY, stats
from view_volume import centered, multiplier

ARMS = ['dimension','instantf','both_scale']


def eligible_rows(n,seed):
    return np.sort(np.random.default_rng(seed).choice(n, size=int(.8*n), replace=False))


def acquire(b):
    x, _, _, _, y, ball, _, _, _, _ = inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    grid = list(radii(b))
    mix = mean_ball(build(x, grid), [3,4,5], grid.index(RADII[b])+1, ball)
    mix.data /= 3
    near = neighbors(x)
    saved = np.load(HERE/f'mass_subsets_{b}.npz')
    for seed in SEEDS:
        rows = eligible_rows(len(x), seed)
        ng = subset(near, rows)
        z, _, residual = graph_basis(ng, 50 if b=='imagenet50' else 100)
        assert residual < 1.e-5
        g = mix[rows][:,rows].tocsr()
        g.sort_indices()
        _, k = next(kernels(g, ng, z))
        z = np.ascontiguousarray(z, dtype=float)
        v = product(z, np.ones(len(z)))*(z.shape[1]/len(z))
        h = multiplier(v, 'dimension')
        f = centered(x[rows])
        dim = rows[immediate(k,z,1400,source_scale=h)]
        np.testing.assert_array_equal(dim, saved[f'{seed}_dimension'])
        fixed = rows[immediate(k,z,1400,features=f)]
        scaled = rows[immediate(k,z,1400,features=f,source_scale=h)]
        assert fixed[0] == scaled[0] == dim[0]
        np.savez_compressed(HERE/f'view_pools_{b}_{seed}.npz', dimension=dim, instantf=fixed, both_scale=scaled)
        print(b, seed, 'dimension reproduced', len(np.setdiff1d(scaled, fixed)), flush=True)


def lock():
    rows = []
    for b in BANKS:
        saved = np.load(HERE/f'mass_subsets_{b}.npz')
        for seed in SEEDS:
            paths = np.load(HERE/f'view_pools_{b}_{seed}.npz')
            np.testing.assert_array_equal(paths['dimension'], saved[f'{seed}_dimension'])
            for m in ARMS:
                a = paths[m]
                assert len(a)==len(np.unique(a))==1400
                rows.append(dict(bank=b, pool_seed=seed, method=m, digest=sha(a)))
    data = pd.DataFrame(rows).to_csv(index=False).encode()
    path = HERE/'view_pools_lock.csv'
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


def score():
    lock()
    records=[]
    for b in BANKS:
        x,test,truth,e,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        for seed in SEEDS:
            rows = eligible_rows(len(x),seed)
            paths = np.load(HERE/f'view_pools_{b}_{seed}.npz')
            ids = np.unique(np.concatenate([paths[m] for m in ARMS]))
            assert np.isin(ids,rows).all()
            sim = test@x[ids].T
            for m in ARMS:
                a=paths[m]
                scores=sim[:,np.searchsorted(ids,a)]
                for budget in BUDGETS:
                    selected=a[:budget]
                    nearest=selected[scores[:,:budget].argmax(1)]
                    for c,v in y.items():
                        records.append(dict(bank=b,condition=c,pool_seed=seed,method=m,budget=budget,seed=0,
                             annotation_sha256=ann[c][1],membership_key=pilot.membership(e[selected],v[selected]),
                             one_nn=100*np.mean(v[nearest]==truth)))
    t = pd.DataFrame(records)
    check = t.merge(pd.read_csv(HERE/'mass_subsets_trials.csv'),
                    on=SUBKEY+['method','seed','annotation_sha256','membership_key'],validate='one_to_one')
    assert len(check)==2030 and len(t)==6090
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    q=t.pivot(index=SUBKEY,columns='method',values='one_nn').reset_index()
    old=pd.read_csv(HERE/'mass_subsets_curves.csv')
    q=q.merge(old,on=SUBKEY,validate='one_to_one',suffixes=('','_replay'))
    np.testing.assert_allclose(q.dimension,q.dimension_replay,atol=1e-6)
    assert len(q)==2030 and q.notna().all().all()
    summary=[]
    for seed,g in q.groupby('pool_seed'):
        for r in stats(g,'1NN',ARMS[1:],['instantf','dimension','now3','unit3','balls'],[1400]):
            summary.append(dict(r,pool_seed=seed))
    summary=pd.DataFrame(summary)
    t.to_csv(HERE/'view_pools_trials.csv',index=False,float_format='%.7f')
    summary.to_csv(HERE/'view_pools_summary.csv',index=False,float_format='%.7f')
    print(summary.query("condition=='clean'").groupby(['method','reference']).agg(
              wins=('wins','sum'),pools=('mean_pp',lambda x:x.gt(0).sum()),mean=('mean_pp','mean')).round(4))


if __name__=='__main__':
    task=sys.argv[1]
    if task=='score':score()
    elif task=='lock':lock()
    else:acquire(task)
