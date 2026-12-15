"""Match acquisition histories, annotation draws and the human-label replication."""
import numpy as np
import pandas as pd
from fresh_gap import ALL,BANKS,CASES,DRAWS,HERE,METHODS,pilot,FIXED
from noise_report import controls

KEY=['bank','draw','condition','budget']
def read():
    trials=[]
    for b in BANKS:
        q=pd.read_csv(HERE/f'gap_draws_{b}.csv')
        assert q.bank.eq(b).all() and set(q.method)==set(ALL)
        ids=np.load(HERE/f'gap_draws_{b}.npz')
        mh=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
        pc=np.load(HERE/f'scale_{b}.npz')[f'plain_{FIXED[b]}']
        plan=[(d,c) for d in DRAWS for c in CASES]
        if b!='imagenet50':plan.append((0,'cifar100n'))
        assert len(q)==len(ALL)*len(plan)*20 and q.seed.eq(0).all()
        assert q.one_nn.between(0,100).all() and q.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        assert q.groupby(['draw','condition']).annotation_sha256.nunique().eq(1).all()
        assert q.annotation_sha256.nunique()==len(plan)
        assert set(zip(q.draw,q.condition))==set(plan)
        for (d,c,m),s in q.groupby(['draw','condition','method']):
            assert list(s.budget)==list(range(100,2001,100))
            if m not in METHODS:continue
            x=ids[f'{d}_{c}_{m}']
            assert len(x)==len(np.unique(x))==2000 and x.min()>=0 and x.max()<(57847 if b=='imagenet50' else 45000)
            ref=mh if m in METHODS[:2] else pc
            np.testing.assert_array_equal(x[:100],ref[:100])
            assert s.changed.tolist()==[len(np.setdiff1d(x[:n],ref[:n])) for n in s.budget]
        trials.append(q)
    frame=pd.concat(trials,ignore_index=True)
    assert frame.loc[frame.bank.ne('imagenet50')].groupby(['draw','condition']).annotation_sha256.nunique().eq(1).all()
    first=frame[frame.budget.eq(100)].pivot(index=KEY,columns='method',values='membership_key')
    assert first[['maxherding',*METHODS[:2]]].nunique(axis=1).eq(1).all()
    assert first[['fine_pc',*METHODS[2:]]].nunique(axis=1).eq(1).all()
    q=frame.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    assert len(q)==760 and not q.isna().any().any()
    keys=['bank','condition','budget']
    h=controls().query('condition=="cifar100n" and bank in ["byol","simclr"]')
    for name in ['relative_grid','noise_comparison']:
        e=pd.read_csv(HERE/f'{name}.csv')
        e=e[e.method.isin(METHODS)]
        h=h.merge(e.pivot(index=keys,columns='method',values='one_nn').reset_index(),on=keys,validate='one_to_one')
    h=h.set_index(keys).sort_index()
    obs=q[q.draw.eq(0)].set_index(keys).sort_index()
    assert h.index.equals(obs.index)
    for m in ALL:np.testing.assert_allclose(obs[m],h[m],atol=1e-5)
    return q

def write():
    q=read()
    q['strongest']=q[['maxherding','fine_pc','plain','probcover']].max(axis=1)
    rows=[]
    for (bank,c),g in q[q.budget.le(1400)].groupby(['bank','condition']):
        for m in METHODS:
            for r in ['maxherding','fine_pc','strongest','mh_disagreement','disagreement']:
                d=g[m]-g[r]
                by_budget=d.groupby(g.budget).mean().round(6)
                by_draw=d.groupby(g.draw).mean()
                assert len(by_budget)==14 and len(by_draw)==(1 if c=='cifar100n' else 3)
                rows.append(dict(bank=bank,condition=c,method=m,reference=r,wins=by_budget.gt(0).sum(),
                                 mean_pp=d.mean(),low_pp=by_draw.min(),high_pp=by_draw.max()))
    result=pd.DataFrame(rows)
    q.to_csv(HERE/'gap_repeat.csv',index=False,float_format='%.7f')
    result.to_csv(HERE/'gap_repeat_scores.csv',index=False,float_format='%.7f')
    sym=result[result.condition.ne('cifar100n')]
    print(sym.groupby(['method','reference']).agg({'wins':'sum','mean_pp':'mean'}).round(3))
    print(sym[sym.reference.eq('strongest')].groupby(['method','bank']).agg({'wins':'sum','mean_pp':'mean'}).round(3))
if __name__=='__main__':write()
