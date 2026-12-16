"""Audit every matched control and separate the effect of starting the weight early."""
import numpy as np
import pandas as pd
from mass_balance import KEY, stats, comparisons
from split_transfer import HERE, BANKS, WEIGHTS, KERNELS, inputs, lock, sha, pilot


def evaluate(b,pins):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    with np.load(HERE/f'split_transfer_{b}.npz') as orders:
        for k in KERNELS:
            ref=orders[k+'_unit']
            for m in WEIGHTS:
                a=orders[k+'_'+m]
                assert sha(a)==pins.loc[(b,k,m),'order_hash']
                sim=test@x[a].T
                for n in range(100,2001,100):
                    ids=a[:n]
                    near=ids[sim[:,:n].argmax(1)]
                    changes=len(np.setdiff1d(ids,ref[:n]))
                    for c,v in y.items():
                        yield dict(bank=b,condition=c,kernel=k,method=m,budget=n,seed=0,
                                   annotation_sha256=ann[c][1],membership_key=pilot.membership(e[ids],v[ids]),
                                   one_nn=100*np.mean(v[near]==truth),changed=changes)


def verify(t):
    assert len(t)==5220 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all()
    assert t[t.budget.eq(100)].groupby(KEY+['kernel']).membership_key.nunique().eq(1).all()
    raw=pd.read_csv(HERE/'immediate_raw.csv')
    shared=raw[raw.geometry.eq('now3')&raw.method.eq('directed')&raw.bank.isin(BANKS)]
    old=pd.read_csv(HERE/'mass_direct_trials.csv').query("method=='unit'")
    controls=pd.concat([old,shared.assign(kernel='shared',method='unit')])
    p=t.merge(controls,on=KEY+['kernel','method','seed','membership_key','annotation_sha256'],validate='one_to_one')
    assert len(p)==1740
    np.testing.assert_allclose(p.one_nn_x,p.one_nn_y,atol=1.e-6,rtol=0)


def report(t):
    cold=pd.read_csv(HERE/'view_split_trials.csv')
    cold=cold[cold.bank.isin(BANKS)&cold.method.isin(WEIGHTS[1:])]
    keys=KEY+['seed','annotation_sha256']
    assert len(cold.merge(t[keys].drop_duplicates(),on=keys,validate='many_to_one'))==len(cold)==1160
    early=cold.pivot(index=KEY,columns='method',values='one_nn').add_prefix('early_').reset_index()
    base=comparisons()
    names=['originals','maxherding','uherding','published','fine_pc','with_npc','extended','budget_oracle','npc']
    rows=[]
    for k in KERNELS:
        q=t[t.kernel.eq(k)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        q=q.merge(base[KEY+names],on=KEY,validate='one_to_one').merge(early,on=KEY,validate='one_to_one')
        assert len(q)==580
        if k!='shared':
            np.testing.assert_allclose(q.unit,q.maxherding if k=='mh' else q.fine_pc,atol=1.e-6)
        else:
            parts=[]
            for w in WEIGHTS[1:]:
                a=q[KEY].assign(method=w,kernel_pp=q.unit-q.fine_pc,weight_pp=q[w]-q.unit,
                    start_pp=q['early_'+w]-q[w],reference_pp=q.fine_pc-q.originals,
                    total_pp=q['early_'+w]-q.originals)
                np.testing.assert_allclose(a.total_pp,a.kernel_pp+a.weight_pp+a.start_pp+a.reference_pp)
                parts.append(a)
            pd.concat(parts).to_csv(HERE/'split_transfer_parts.csv',index=False,float_format='%.7f')
        family=stats(q,'1NN',WEIGHTS[1:],['unit','instantf',*names,'early_instantf','early_visual_prediction'],[1400,2000])
        rows.extend(dict(r,kernel=k) for r in family)
    s=pd.DataFrame(rows)
    s.to_csv(HERE/'split_transfer_summary.csv',index=False,float_format='%.7f')
    print(s.query('condition=="clean" and limit==1400 and reference in ["unit","originals"]').pivot(
        index=['bank','kernel','method'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    lock()
    pins=pd.read_csv(HERE/'split_transfer_lock.csv').set_index(['bank','kernel','method'])
    t=pd.DataFrame([row for b in BANKS for row in evaluate(b,pins)])
    verify(t)
    t.to_csv(HERE/'split_transfer_trials.csv',index=False,float_format='%.7f')
    report(t)
