"""Paired comparison with Effective dimension on the original and 80% pools."""
import sys
import numpy as np
import pandas as pd
from mass_means import HERE,ALL,BANKS,KEY,RULES,HIST,SEEDS,BUDGETS,inputs,ms,pilot,sha,screen
from class_report import stats

SUBKEY=KEY+['pool_seed']


def compare():
    t=pd.read_csv(HERE/'mass_means_trials.csv')
    ref=pd.read_csv(HERE/'mass_shrink_trials.csv').query("method=='dimension'")
    a=pd.concat([t,ref],ignore_index=True).pivot(index=KEY,columns='method',values='one_nn').reset_index()
    assert len(a)==980 and a.notna().all().all()
    r=pd.DataFrame(stats(a,'1NN',RULES,['dimension'],[1400,2000]))
    r.to_csv(HERE/'mass_means_delta.csv',index=False,float_format='%.7f')
    old=pd.read_csv(HERE/'mass_means_summary.csv')
    q=pd.concat([old[old.reference.eq('originals')],r],ignore_index=True)
    pick=screen.choice()
    d=q[q.limit.eq(1400)&q.condition.eq('clean')&q.bank.isin(BANKS)]
    print(d.pivot(index=['bank','method'],columns='reference',values=['wins','mean_pp']).round(4))
    t=d[d.method.eq(pick)]
    passed=(t[t.reference.eq('originals')].wins.ge(12).all() and t[t.reference.eq('originals')].mean_pp.ge(.50).all()
            and t[t.reference.eq('dimension')].mean_pp.ge(-.05).all())
    assert len(t)==6
    print('Selected',pick,'promote',passed)


def measure(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    pins=pd.read_csv(HERE/'mass_subsets_lock.csv').set_index(['bank','pool_seed','method'])
    saved=np.load(HERE/f'mass_subsets_{b}.npz')
    records=[]
    for seed in SEEDS:
        pool=np.random.default_rng(seed).choice(len(x),size=int(.8*len(x)),replace=False)
        orders={m:saved[f'{seed}_{m}'] for m in HIST}
        for m,a in orders.items():
            assert sha(a)==pins.loc[(b,seed,m),'order_digest'] and np.isin(a,pool).all()
        # Evaluate the union once and keep each selector's own tie order.
        ids=np.unique(np.concatenate(list(orders.values())))
        sim=test@x[ids].T
        for m,a in orders.items():
            similarities=sim[:,np.searchsorted(ids,a)]
            for n in BUDGETS:
                selected=a[:n]
                near=selected[similarities[:,:n].argmax(1)]
                for c,v in y.items():
                    records.append(dict(bank=b,condition=c,pool_seed=seed,method=m,budget=n,seed=0,
                         annotation_sha256=ann[c][1],membership_key=pilot.membership(e[selected],v[selected]),
                         one_nn=100*np.mean(v[near]==truth)))
    return records


def report():
    t=pd.DataFrame([row for b in ALL for row in measure(b)])
    assert len(t)==17150 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    archive=pd.concat([pd.read_csv(HERE/f'immediate_pools_{b}.csv') for b in ALL])
    shared=t.merge(archive,on=SUBKEY+['method','annotation_sha256','membership_key'],validate='one_to_one')
    assert len(shared)==3430
    np.testing.assert_allclose(shared.one_nn_x,shared.one_nn_y,atol=1e-6)
    q=t.pivot(index=SUBKEY,columns='method',values='one_nn').reset_index()
    old=pd.read_csv(HERE/'immediate_pool.csv')
    q=q.merge(old,on=SUBKEY,validate='one_to_one',suffixes=('','_replay'))
    assert len(q)==3430 and q.notna().all().all()
    np.testing.assert_allclose(q.now3,q.now3_replay,atol=1e-6)
    q['balls']=q[['anchor_pc','fine_pc','binary3']].max(axis=1)
    q=q[SUBKEY+HIST+['anchor_pc','fine_pc','binary3','unit3','balls']]
    records=[]
    for seed,rows in q.groupby('pool_seed'):
        for r in stats(rows,'1NN',HIST[1:],['now3','dimension','unit3','balls'],[1400]):
            records.append(dict(r,pool_seed=seed))
    table=pd.DataFrame(records)
    t.to_csv(HERE/'mass_subsets_trials.csv',index=False,float_format='%.7f')
    q.to_csv(HERE/'mass_subsets_curves.csv',index=False,float_format='%.7f')
    table.to_csv(HERE/'mass_subsets_summary.csv',index=False,float_format='%.7f')
    print(table.query("condition=='clean'").groupby(['method','reference']).agg(
            wins=('wins','sum'),pools=('mean_pp',lambda v:v.gt(0).sum()),gain=('mean_pp','mean')).round(4))


if __name__=='__main__':
    if sys.argv[1]=='full':compare()
    elif sys.argv[1]=='subsets':report()
