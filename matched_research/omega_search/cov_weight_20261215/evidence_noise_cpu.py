"""Unmodified neural training at the existing matched noisy checkpoints."""
import sys
import pandas as pd
import numpy as np
from evidence import HERE,BANKS,sha,pilot
from noise_cpu import STEPS,cases,PAIR,METHODS
from noise_report import KEY

ARMS=['feature','scalar']

def data(b):
    q=pd.concat([pd.read_csv(HERE/f'evidence_{phase}_trials.csv') for phase in ['pilot','extra']])
    t=pd.read_csv(HERE/'cv_trials.csv')
    d=pd.concat([q[q.method.eq('feature')],t[t.method.eq('scalar')]])
    f=d[d.bank.eq(b)&d.budget.isin(STEPS)&d.condition.isin(cases(b))]
    assert len(f)==len(cases(b))*6 and f.seed.eq(0).all()
    return f[PAIR+['one_nn']]

def run(b):
    import local_check
    local_check.torch.set_num_threads(1)
    truth=data(b).set_index(['condition','method','budget'])
    old=np.load(HERE/f'mix_orders_{b}.npz')['average3_scalar']
    pilot_ids=np.load(HERE/f'evidence_pilot_{b}.npz')
    extra_ids=np.load(HERE/f'evidence_extra_{b}.npz')
    def select(bank,c,name,n,eligible,y):
        m=name.removeprefix('evnoisy_')
        if m=='scalar':a=old
        else:a=(pilot_ids if c=='cifar100n' else extra_ids)[c+'_feature']
        assert pilot.membership(eligible[a[:n]],y[a[:n]])==truth.loc[c,m,n].membership_key
        return a[:n]
    local_check.run(b,cases(b),['evnoisy_'+m for m in ARMS],STEPS,external=select)

def report():
    base=pd.read_csv(HERE/'noise_mlp.csv')
    base=base[base.bank.isin(BANKS)&base.method.isin(METHODS[:3])]
    tables=[base]
    for b in BANKS:
        ctl=data(b)
        for c in cases(b):
            for m in ARMS:
                r=pd.read_csv(HERE/b/'human_cpu'/f'{c}_evnoisy_{m}.csv')
                assert sorted(r.budget)==STEPS and r.method.eq('evnoisy_'+m).all()
                a=r.assign(method=m).merge(ctl,on=PAIR,validate='one_to_one')
                assert len(a)==3
                tables.append(a)
    df=pd.concat(tables,ignore_index=True)
    assert len(df)==120 and df.groupby(KEY).method.nunique().eq(5).all()
    assert df.seed.eq(0).all() and df.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    hist=pd.read_csv(HERE/'evidence_mlp.csv')
    check=df.merge(hist,on=PAIR,validate='one_to_one')
    assert len(check)==30
    for key in ('cpu_mlp','one_nn'):
        np.testing.assert_allclose(check[key+'_x'],check[key+'_y'],atol=1e-6)
    df.to_csv(HERE/'evidence_noise_mlp.csv',index=False,float_format='%.7f')
    q=df.pivot(index=KEY,columns='method',values='cpu_mlp')
    diff=q.feature-q[METHODS[:3]].max(axis=1)
    print(diff.groupby(level=[0,1]).agg(['mean',lambda x:x.gt(0).sum()]).round(3))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
