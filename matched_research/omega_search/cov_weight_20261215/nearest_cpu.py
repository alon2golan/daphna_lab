"""Paired CPU audit on the new geometric order with the existing reference loop."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from spread_cpu import HERE,STEPS,cases,RADII

def fit(bank,method):
    import local_check
    local_check.torch.set_num_threads(2)
    fname,order=FILES[method]
    orders=np.load(HERE/f'{fname}_{bank}.npz')
    def select(bk,c,m,b,eligible,y):
        assert bk==bank and m==method
        return orders[order][:b]
    local_check.run(bank,cases(bank),[method],STEPS,external=select)

FILES={'nr_spread':('nearest','spread'),'cold_source':('coherence','cold_source')}

def report(method):
    fname,_=FILES[method]
    candidate='nearest_spread' if method=='nr_spread' else 'cold_source'
    out=[]
    for bank in RADII:
        source=pd.read_csv(HERE/f'{fname}_{bank}.csv')
        for c in cases(bank):
            rec=pd.read_csv(HERE/bank/f'human_cpu/{c}_{method}.csv')
            assert rec.method.eq(method).all() and sorted(rec.budget)==STEPS
            rec['method']=candidate
            checked=source.merge(rec,validate='one_to_one')
            assert len(checked)==len(STEPS)
            out.append(checked)
    result=pd.concat(out)
    base=pd.read_csv(HERE/'spread_cpu.csv')
    data=pd.concat([result,base])
    assert data.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    if method=='nr_spread':assert data[data.budget==100].groupby(['bank','condition']).membership_key.nunique().eq(1).all()
    t=data.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    assert not t.isna().any().any()
    if method=='nr_spread':assert t.xs(100,level=2).round(7).nunique(axis=1).eq(1).all()
    for col in ['plain','spread']:
        a=(t[candidate]-t[col]).round(6)
        print(col,pd.concat([a.groupby(level=[0,1]).mean(),a.gt(0).groupby(level=[0,1]).sum()],axis=1))
    result.to_csv(HERE/f'{fname}_cpu.csv',index=False,float_format='%.7f')
if __name__=='__main__':
    mode=sys.argv[2] if len(sys.argv)>2 else 'nr_spread'
    if sys.argv[1]=='report':report(mode)
    else:fit(sys.argv[1],mode)
