"""Link the untouched reference fits, the historical sweep and the new CPU and pool checks."""
import sys
import pandas as pd
import numpy as np
from direction_cpu import cases,source,PAIR,STEPS,PRIMARY
from direction_anchor import HERE,FIXED,RADII
from direction_repeat import VALID, SEEDS, BUDGETS
from noise_report import KEY

def mlp():
    added=[]
    for b in FIXED:
        for section in (['anchor','fine'] if FIXED[b]!=RADII[b] else ['anchor']):
            raw,_,arms=source(b,section)
            for c in cases(b):
                for m in arms:
                    name='direction_'+section+'_'+m
                    scores=pd.read_csv(HERE/b/f'human_cpu/{c}_{name}.csv')
                    assert scores.bank.eq(b).all() and scores.method.eq(name).all() and scores.condition.eq(c).all()
                    assert sorted(scores.budget)==STEPS and scores.seed.eq(0).all() and scores.cpu_mlp.between(0,100).all()
                    verified=scores.assign(method=m).merge(raw,on=PAIR,validate='one_to_one')
                    assert len(verified)==14
                    added.append(verified.assign(section=section))
    new=pd.concat(added,ignore_index=True)
    assert len(new)==336
    # Re-use existing control fits. Check plotted 1NN, ordered budget and membership as well.
    cpu=pd.read_csv(HERE/'transfer_mlp.csv')
    more=pd.read_csv(HERE/'fine_mlp.csv')
    assert len(cpu)==504 and len(more)==42
    lists=[]
    for b in FIXED:
        raw=pd.read_csv(HERE/'direction_anchor_raw.csv')
        hist=cpu[cpu.bank.eq(b)].replace({'method':{'cold_source':'directed','plain':'pc'}})
        same=hist.merge(raw[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
        assert len(same)==len(cases(b))*28
        np.testing.assert_allclose(same.one_nn_x,same.one_nn_y,atol=1e-5)
        second=more[more.bank.eq(b)]
        if FIXED[b]==RADII[b]:second=hist[hist.method.eq('pc')].assign(method='fine_pc')
        rows=new[new.bank.eq(b)&new.section.eq('anchor')].copy()
        part=pd.concat([hist,second,rows],ignore_index=True)
        extra=part[part.method.isin(['directed','directed_ridge'])]
        if FIXED[b]!=RADII[b]:
            extra=new[new.bank.eq(b)&new.section.eq('fine')]
        joined=pd.concat([part,extra.assign(method='fine_'+extra.method)],ignore_index=True)
        lists.append(joined)
    t=pd.concat(lists,ignore_index=True)
    assert len(t)==126*9 and t.groupby(KEY).method.nunique().eq(9).all()
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all() and t.seed.eq(0).all()
    assert t.cpu_mlp.between(0,100).all() and t.one_nn.between(0,100).all()
    assert t[t.budget.eq(100)&t.method.isin(['directed',*PRIMARY])].groupby(KEY[:2]).membership_key.nunique().eq(1).all()
    t=t[PAIR+['one_nn','cpu_mlp']]
    t.to_csv(HERE/'direction_mlp.csv',index=False,float_format='%.7f')
    a=t.pivot(index=KEY,columns='method',values='cpu_mlp')
    best=a[['uherding','maxherding','pc','fine_pc']].max(axis=1,skipna=False)
    delta=a[['directed',*PRIMARY,'fine_directed_ridge']].sub(best,axis=0).round(6)
    print(delta.groupby(level=[0,1]).mean().round(3).to_string())
    print(delta.gt(0).groupby(level=[0,1]).sum().to_string())

def pool():
    rows=[]
    agg=[]
    methods={'anchor_pc','fine_pc','directed','directed_scalar'}
    idx=['bank','condition','pool_seed','budget','method']
    for b in FIXED:
        raw=pd.read_csv(HERE/f'direction_pools_{b}.csv')
        assert set(raw.method)==methods and raw.bank.eq(b).all() and not raw.duplicated(idx).any()
        control=pd.read_csv(HERE/f'pool_{b}.csv').replace({'method':{'cold_source':'directed','plain':'anchor_pc'}})
        paired=control.merge(raw,on=idx+['membership_key','annotation_sha256'],validate='one_to_one')
        assert len(paired)==len(raw)//2==len(control)*2//3
        np.testing.assert_allclose(paired.one_nn_x,paired.one_nn_y,atol=1e-6)
        assert raw.groupby('condition').annotation_sha256.nunique().eq(1).all()
        order=np.load(HERE/f'direction_pools_{b}.npz')
        total=57847 if b=='imagenet50' else 45000
        for s in SEEDS:
            pool_ids=np.random.default_rng(s).choice(total,size=int(.8*total),replace=False)
            for m in methods:
                ids=order[f'{s}_{m}']
                assert len(ids)==len(np.unique(ids))==1400 and np.isin(ids,pool_ids).all()
            np.testing.assert_array_equal(order[f'{s}_directed'][:100],order[f'{s}_directed_scalar'][:100])
        table=raw.pivot(index=idx[:-1],columns='method',values='one_nn').reset_index()
        assert table[list(methods)].notna().all().all()
        rows.append(table)
        for c,p in table.groupby('condition'):
            assert len(p)==70 and sorted(p.pool_seed.unique())==list(SEEDS) and sorted(p.budget.unique())==list(BUDGETS)
            for r,score in [('directed',p.directed),('anchor_pc',p.anchor_pc),('stronger_pc',p[['anchor_pc','fine_pc']].max(axis=1))]:
                d=(p.directed_scalar-score).round(6)
                per_budget=d.groupby(p.budget).mean().round(6)
                per_pool=d.groupby(p.pool_seed).mean()
                agg.append(dict(bank=b,condition=c,reference=r,wins=per_budget.gt(0).sum(),
                                ties=per_budget.eq(0).sum(),mean_pp=d.mean(),positive=per_pool.gt(0).sum(),
                                low=per_pool.min(),high=per_pool.max()))
    full=pd.concat(rows,ignore_index=True)
    assert len(full)==3430
    full.to_csv(HERE/'direction_pool_raw.csv',index=False,float_format='%.7f')
    gains=pd.DataFrame(agg)
    gains.to_csv(HERE/'direction_pool_scores.csv',index=False,float_format='%.7f')
    print(gains[gains.condition.eq('clean')].round(3).to_string(index=False))

if __name__=='__main__':
    for name in sys.argv[1:]:
        {'pool':pool,'mlp':mlp}[name]()
