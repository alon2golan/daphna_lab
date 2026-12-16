"""True classifier comparison on the preselected rules. Reuse the common 100-image fit."""
import sys
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,STEPS,cases,pilot,sha
from transfer_cpu_report import PAIR
from noise_report import KEY

SELECTED=['leading','lead']
TRAIN=['scalar',*SELECTED]
CONTROLS=['maxherding','uherding','pc','fine_pc','mix_unit','mix_ball','now3']
BUDGETS=[n for n in STEPS if n<=1400]

def fit(b):
    import local_check
    local_check.torch.set_num_threads(1)
    manifest=pd.read_csv(HERE/'cv_pilot_lock.csv')
    manifest=manifest[manifest.bank.eq(b)].set_index(['condition','method'])
    orders=np.load(HERE/f'cv_pilot_{b}.npz')
    shared=np.load(HERE/f'immediate_orders_{b}.npz')['now3_directed']
    for c in cases(b):
        for m in TRAIN:
            a=orders[c+'_'+m]
            assert sha(a)==manifest.loc[c,m].order_digest
            np.testing.assert_array_equal(a[:100],shared[:100])
    def select(bank,c,name,n,eligible,y):
        m=name.removeprefix('cvote_')
        ids=orders[c+'_'+m][:n]
        assert bank==b and n in BUDGETS and len(ids)==len(np.unique(ids))==n
        return ids
    local_check.run(b,cases(b),['cvote_'+m for m in TRAIN],BUDGETS[1:],external=select)

def report():
    observed=pd.read_csv(HERE/'immediate_mlp.csv')
    hist=observed[observed.method.isin(CONTROLS)]
    first=hist[hist.method.eq('mix_unit')&hist.budget.eq(100)].drop(columns='one_nn')
    added=[first.assign(method=m) for m in TRAIN]
    for b in FIXED:
        for c in cases(b):
            for m in TRAIN:
                new=pd.read_csv(HERE/b/'human_cpu'/f'{c}_cvote_{m}.csv')
                assert new.bank.eq(b).all() and new.condition.eq(c).all() and new.method.eq('cvote_'+m).all()
                assert sorted(new.budget)==BUDGETS[1:]
                added.append(new.assign(method=m))
    scores=pd.concat(added,ignore_index=True)
    raw=pd.concat([pd.read_csv(HERE/f'cv_pilot_scores_{b}.csv') for b in FIXED],ignore_index=True)
    paired=scores.merge(raw[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(scores)==len(paired)==len(TRAIN)*126
    check=raw[raw.method.eq('unit')].assign(method='mix_unit')
    assert len(check.merge(hist,on=PAIR,validate='one_to_one'))==126
    t=pd.concat([paired,hist],ignore_index=True)
    assert len(t)==1260 and t.groupby(KEY).method.nunique().eq(10).all() and t.seed.eq(0).all()
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all() and t.cpu_mlp.between(0,100).all()
    t.to_csv(HERE/'cv_mlp.csv',index=False,float_format='%.7f')
    q=t.query('condition=="clean"').pivot(index=KEY,columns='method',values='cpu_mlp')
    for m in TRAIN:
        d=q[m]-q[CONTROLS[:4]].max(axis=1)
        print(m,d.groupby(level=0).agg(['mean',lambda x:x.round(6).gt(0).sum()]).round(3))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:fit(b)
