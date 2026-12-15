"""Audit and compare controls across all cells. Never use a per-cell chosen variant."""
import pandas as pd
import numpy as np
from transfer_table import HERE, BANKS, EXTRA
from fermat_report import FERMAT
IDX=['bank','condition','budget','radius']
KEYS=IDX+['seed','annotation_sha256']
GRIDS={'size':['solo','directed3','reciprocal3','directed39','reciprocal39'],
       'exclude':['pc_noself','directed_no_target','directed_no_vote','mutual_no_target','mutual_no_vote'],
       'average':[f'ball{k}_{m}' for k in (3,7) for m in ('plain','directed','mutual')]}

def baseline():
    left=pd.concat([pd.read_csv(HERE/f'{name}.csv') for name in ['spread','transfer_extra']])
    q=left.merge(pd.read_csv(HERE/'fermat_grid.csv'),on=IDX,validate='one_to_one')
    assert len(q)==980
    q['best3']=q[['maxherding','probcover','plain','uherding']].max(axis=1,skipna=False)
    q['combined']=q[['all',*FERMAT]].max(axis=1,skipna=False)
    return q

def checked(tag,b,methods):
    source='transfer' if b in EXTRA else 'coherence'
    parent=pd.read_csv(HERE/f'{source}_{b}.csv')
    parent=parent[parent.method.eq('cold_source')]
    trial=pd.read_csv(HERE/f'{tag}_{b}.csv')
    assert trial.method.isin(methods).all() and trial.one_nn.between(0,100).all()
    assert len(trial)==len(parent)*len(methods) and trial.seed.eq(0).all()
    joined=trial.merge(parent[KEYS],on=KEYS,validate='many_to_one')
    assert len(joined)==len(trial)
    raw=trial.pivot(index=IDX,columns='method',values='one_nn')
    assert raw.notna().all().all() and sorted(raw.columns)==sorted(methods)
    with np.load(HERE/f'{tag}_{b}.npz') as order:
        for m in methods:
            ids=order[m]
            assert len(ids)==len(np.unique(ids))==2000
            assert ids.min()>=0 and ids.max()<(57847 if b=='imagenet50' else 45000)
    return raw.reset_index()


def strengthened(q):
    totals=[]
    for b in BANKS:
        candidates=pd.read_csv(HERE/f'scale_scores_{b}.csv')
        plain=candidates[candidates.method.eq('plain')]
        table=plain.pivot(index=['condition','budget'],columns='radius',values='one_nn')
        winners=table.loc['clean'].loc[:1400].mean()
        r=winners.idxmax()
        assert r==dict(byol=600,simclr=650,barlow=650,moco=625,imagenet50=825)[b]
        hist=q[q.bank.eq(b)].set_index(['condition','budget'])
        np.testing.assert_allclose(table[round(hist.radius.iloc[0]*1000)],hist.plain,atol=1e-6)
        totals.append(pd.DataFrame({'fine_pc':table[r],'fine_radius':r/1000,
                         'pc_envelope':table.max(axis=1,skipna=False)}).reset_index().assign(bank=b))
    return pd.concat(totals,ignore_index=True)

def compare(extra,methods):
    q=baseline().merge(extra,on=IDX,validate='one_to_one')
    q['old3']=q.best3
    q['best3']=q[['best3','fine_pc']].max(axis=1,skipna=False)
    for k in ('all','combined'):
        q[k]=q[[k,'fine_pc']].max(axis=1,skipna=False)
    q['stress']=q[['pc_envelope','combined']].max(axis=1,skipna=False)
    stats=[]
    for (b,c),t in q[q.budget<=1400].groupby(['bank','condition']):
        for ref in ('plain','old3','fine_pc','best3','all','combined','stress','mutual_source','cold_source'):
            for m in methods:
                d=(t[m]-t[ref]).round(6)
                assert len(d)==14 and d.notna().all()
                stats.append(dict(bank=b,condition=c,method=m,reference=ref,wins=d.gt(0).sum(),
                                  ties=d.eq(0).sum(),mean_pp=d.mean(),min_pp=d.min()))
    return pd.DataFrame(stats)


def write():
    names=[m for group in GRIDS.values() for m in group]
    extra=None
    for tag,methods in GRIDS.items():
        arm=pd.concat([checked(tag,b,methods) for b in BANKS],ignore_index=True)
        extra=arm if extra is None else extra.merge(arm,on=IDX,validate='one_to_one')
    assert len(extra)==980
    extra=extra.merge(strengthened(baseline()),on=['bank','condition','budget'],validate='one_to_one')
    stats=compare(extra,names+['cold_source','mutual_source','cold_spread'])
    extra.to_csv(HERE/'peer_grid.csv',index=False,float_format='%.7f')
    stats.to_csv(HERE/'peer_scores.csv',index=False,float_format='%.7f')
    for ref in ('best3','combined'):
        s=stats[stats.condition.eq('clean')&stats.reference.eq(ref)].copy()
        s['cell']=[f'{n}/{d:+.2f}' for n,d in zip(s.wins,s.mean_pp)]
        print(ref,s.pivot(index='method',columns='bank',values='cell').to_string())
if __name__=='__main__':write()
