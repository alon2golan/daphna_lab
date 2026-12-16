"""Unchanged neural evaluation for the rule shortlisted before 1NN testing."""
import sys
import numpy as np
import pandas as pd
from evidence import HERE,BANKS,cases,sha
from transfer_cpu_report import PAIR
from noise_report import KEY

NEW='feature'
def fit(b,shard=0,total=1,phase='pilot',method=NEW):
    import local_check
    assert 0<=shard<total
    local_check.torch.set_num_threads(1)
    pins=pd.read_csv(HERE/f'evidence_{phase}_lock.csv')
    pins=pins[pins.bank.eq(b)&pins.method.eq(method)].set_index('condition')
    paths=np.load(HERE/f'evidence_{phase}_{b}.npz')
    control=np.load(HERE/f'cv_pilot_{b}.npz')
    for c in cases(b):
        a=paths[c+'_'+method]
        assert sha(a)==pins.loc[c].order_digest
        np.testing.assert_array_equal(a[:100],control[c+'_scalar'][:100])
    def select(bank,c,name,n,eligible,y):
        return paths[c+'_'+method][:n]
    local_check.run(b,cases(b),[f'ev_{method}_{shard}'],list(range(200,1401,100))[shard::total],external=select)

def report(phase='pilot',method=NEW,banks=BANKS):
    past=pd.read_csv(HERE/'cv_mlp.csv')
    past=past[past.bank.isin(banks)].copy()
    first=past[past.method.eq('scalar')&past.budget.eq(100)].drop(columns='one_nn')
    new=[first]
    for b in banks:
        for c in cases(b):
            tmp=pd.concat([pd.read_csv(p) for p in (HERE/b/'human_cpu').glob(f'{c}_ev_{method}_*.csv')])
            assert sorted(tmp.budget)==list(range(200,1401,100)) and tmp.bank.eq(b).all() and tmp.condition.eq(c).all()
            new.append(tmp)
    fits=pd.concat(new,ignore_index=True).assign(method=method)
    test=pd.read_csv(HERE/f'evidence_{phase}_trials.csv')
    a=fits.merge(test[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    n=sum(len(cases(b)) for b in banks)*14
    assert len(a)==len(fits)==n and a.cpu_mlp.between(0,100).all()
    out=pd.concat([past,a],ignore_index=True)
    assert len(out)==11*n and out.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    assert out.groupby(KEY).method.nunique().eq(11).all() and out.seed.eq(0).all()
    out.to_csv(HERE/{'pilot':'evidence_mlp.csv','blend':'evidence_blend_mlp.csv','hold':'evidence_hold_mlp.csv'}.get(phase,f'evidence_{phase}_mlp.csv'),index=False,float_format='%.7f')
    z=out.pivot(index=KEY,columns='method',values='cpu_mlp')
    d=(z[method]-z[['uherding','maxherding','pc','fine_pc']].max(axis=1)).round(6)
    print(d.groupby(level=[0,1]).agg(['mean',lambda a:a.gt(0).sum()]).round(3))
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(sys.argv[1],*map(int,sys.argv[2:]))
