"""Fit only changed guarded selections and verify every reuse against the paired trajectory."""
import sys
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,cases,sha
from transfer_cpu_report import PAIR

def fit(b,slice_id=0,shards=1):
    import local_check
    local_check.torch.set_num_threads(1)
    orders=np.load(HERE/f'pending_{b}.npz')
    pins=pd.read_csv(HERE/'pending_lock.csv')
    pins=pins[pins.bank.eq(b)&pins.method.eq('guard')].set_index('condition')
    for c in cases(b):
        a=orders[c+'_guard']
        assert sha(a)==pins.loc[c].order_digest
        np.testing.assert_array_equal(a[:100],orders[c+'_now3'][:100])
    def select(bank,c,name,n,eligible,y):
        return orders[c+'_guard'][:n]
    assert 0<=slice_id<shards
    local_check.run(b,cases(b),[f'pending_guard_{slice_id}'],list(range(200,1401,100))[slice_id::shards],external=select)

def report():
    trials=pd.read_csv(HERE/'pending_trials.csv')
    guard=trials[trials.budget.le(1400)&trials.method.eq('guard')]
    data=pd.read_csv(HERE/'immediate_mlp.csv')
    current=data[data.method.eq('now3')].set_index(['bank','condition','budget'])
    output=[]
    for b in FIXED:
        ids=np.load(HERE/f'pending_{b}.npz')
        for c in cases(b):
            source=ids[c+'_now3']
            s=ids[c+'_guard']
            files=list((HERE/b/'human_cpu').glob(c+'_pending_guard_*.csv'))
            fits=pd.concat([pd.read_csv(p) for p in files],ignore_index=True) if files else None
            for n in range(100,1401,100):
                if np.array_equal(s[:n],source[:n]):
                    row=current.loc[b,c,n].to_dict()
                    del row['one_nn']
                    row.update(bank=b,condition=c,budget=n)
                else:
                    nfit=fits[fits.budget.eq(n)]
                    assert len(nfit)==1
                    row=nfit.iloc[0].to_dict()
                row.update(method='guard')
                output.append(row)
    paired=guard.merge(pd.DataFrame(output),on=PAIR,validate='one_to_one')
    assert len(paired)==126 and paired.cpu_mlp.between(0,100).all()
    paired.to_csv(HERE/'pending_mlp.csv',index=False,float_format='%.7f')
    t=pd.concat([data,paired])
    t=t.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    a=t.guard-t[['pc','fine_pc','maxherding','uherding']].max(axis=1)
    print(pd.concat([a.groupby(level=[0,1]).mean(),a.round(6).gt(0).groupby(level=[0,1]).sum()],axis=1))
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(sys.argv[1],*map(int,sys.argv[2:]))
