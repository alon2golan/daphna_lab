"""Use the same noisy samples as the feature vote comparison to evaluate the combined rule."""
import sys
import numpy as np
import pandas as pd
from evidence_noise_cpu import HERE,BANKS,pilot,STEPS,cases,PAIR,KEY

def data(b):
    t=pd.concat([pd.read_csv(HERE/f'evidence_{phase}_trials.csv') for phase in ['blend','noisy']])
    d=t[t.method.eq('times')&t.bank.eq(b)&t.condition.isin(cases(b))&t.budget.isin(STEPS)]
    assert len(d)==3*len(cases(b)) and d.seed.eq(0).all()
    return d[PAIR+['one_nn']]

def run(b):
    import local_check
    local_check.torch.set_num_threads(1)
    expected=data(b).set_index(['condition','budget'])
    clean=np.load(HERE/f'evidence_blend_{b}.npz')
    extra=np.load(HERE/f'evidence_noisy_{b}.npz')
    def select(bank,c,name,n,eligible,y):
        a=(clean if c=='cifar100n' else extra)[c+'_times'][:n]
        assert pilot.membership(eligible[a],y[a])==expected.loc[c,n].membership_key
        return a
    local_check.run(b,cases(b),['evnoisy_times'],STEPS,external=select)

def report():
    parts=[]
    for b in BANKS:
        expected=data(b)
        for c in cases(b):
            t=pd.read_csv(HERE/b/'human_cpu'/f'{c}_evnoisy_times.csv')
            assert sorted(t.budget)==STEPS and t.method.eq('evnoisy_times').all()
            join=t.assign(method='times').merge(expected,on=PAIR,validate='one_to_one')
            assert len(join)==3
            parts.append(join)
    new=pd.concat(parts,ignore_index=True)
    assert len(new)==24 and new.cpu_mlp.between(0,100).all()
    previous=pd.read_csv(HERE/'evidence_blend_mlp.csv')
    replay=new.merge(previous,on=PAIR,validate='one_to_one')
    assert len(replay)==6
    for metric in ('cpu_mlp','one_nn'):
        np.testing.assert_allclose(replay[metric+'_x'],replay[metric+'_y'],atol=1e-6)
    new.to_csv(HERE/'evidence_noise_product.csv',index=False,float_format='%.7f')
    t=pd.concat([new,pd.read_csv(HERE/'evidence_noise_mlp.csv')])
    assert t.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    q=t.pivot(index=KEY,columns='method',values='cpu_mlp')
    best=q[['fine_pc','maxherding','uherding']].max(axis=1,skipna=False)
    d=q[['times','feature','scalar']].sub(best,axis=0).round(6)
    print(d.groupby(level=[0,1]).mean().round(3))
    print(d.gt(0).groupby(level=[0,1]).sum())
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:run(sys.argv[1])
