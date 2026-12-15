"""Check Gaussian controls against the archived native choices and strongest references."""
import numpy as np
import pandas as pd
from noise_report import controls, KEY
from relative_gain import BANKS, METHODS, HERE, pilot

COMPARISONS=['maxherding','uherding','fine_pc','best3','npc','all','combined','mh_disagreement','disagreement']

def collect():
    pieces=[]
    for b in BANKS:
        data=pd.read_csv(HERE/f'relative_gain_{b}.csv')
        base=pd.read_csv(pilot.BASE/f'adaptive_coverage/split_20261208/exports/{b}/accuracy.csv')
        refs=base.loc[base.method.eq('maxherding')].assign(bank=b)
        assert len(refs)==(180 if b=='imagenet50' else 200)
        assert len(data)==len(refs)*3 and sorted(data.method.unique())==sorted(METHODS)
        assert data.one_nn.between(0,100).all() and data.seed.eq(0).all()
        assert data.changed.between(0,data.budget-100).all()
        a=data.merge(refs,on=KEY+['seed','annotation_sha256'],validate='many_to_one')
        assert len(a)==len(data)
        start=a[a.budget.eq(100)]
        assert start.membership_key_x.eq(start.membership_key_y).all()
        np.testing.assert_allclose(start.one_nn_x,start.one_nn_y,atol=1e-6)
        archive=np.load(HERE/f'relative_gain_{b}.npz')
        parent=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
        for (c,m),s in data.groupby(['condition','method']):
            ids=archive[c+'_'+m]
            assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<(57847 if b=='imagenet50' else 45000)
            np.testing.assert_array_equal(ids[:100],parent[:100])
            if m=='normalized':
                np.testing.assert_array_equal(ids,archive['clean_normalized'])
            assert s.budget.tolist()==list(range(100,2001,100))
            assert [len(np.setdiff1d(ids[:n],parent[:n])) for n in s.budget]==s.changed.tolist()
        pieces.append(data)
    t=pd.concat(pieces,ignore_index=True)
    f=controls()
    q=f[f.bank.isin(BANKS)].merge(t.pivot(index=KEY,columns='method',values='one_nn').reset_index(),
                                   on=KEY,validate='one_to_one')
    pc=pd.read_csv(HERE/'noise_comparison.csv')
    pc=pc.loc[pc.method.eq('disagreement'),KEY+['one_nn']].rename(columns={'one_nn':'disagreement'})
    q=q.merge(pc,on=KEY,validate='one_to_one')
    assert len(q)==580
    paired=[]
    for (b,c),g in q[q.budget.le(1400)].groupby(['bank','condition']):
        assert len(g)==14
        for m in METHODS:
            for r in COMPARISONS:
                d=(g[m]-g[r]).round(6)
                assert d.notna().all()
                paired.append(dict(bank=b,condition=c,method=m,reference=r,wins=d.gt(0).sum(),
                                   ties=d.eq(0).sum(),mean_pp=d.mean()))
    s=pd.DataFrame(paired)
    t.to_csv(HERE/'relative_grid.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'relative_scores.csv',index=False,float_format='%.7f')
    s['group']=s.condition.str.replace(r'\d+$','',regex=True)
    print(s[s.reference.isin(['maxherding','best3','combined','mh_disagreement','disagreement'])].groupby(
        ['method','reference','group']).agg({'wins':'sum','mean_pp':'mean'}).unstack(2).round(2).to_string())

if __name__=='__main__':collect()
