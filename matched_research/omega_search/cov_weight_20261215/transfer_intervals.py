"""Class-stratified paired inference, one contribution per independent test image."""
import sys
import numpy as np
import pandas as pd
from transfer_votes import PINS,load,HERE
import pilot
from spread_uncertainty import resample
from transfer_table import BANKS
from spread_cpu import cases

def statistics(b,mutual=False):
    if b in PINS:
        x,test,truth,e,y,_=load(b)
        h=np.load(HERE/f'transfer_{b}.npz')
        pool={'plain':h['probcover'],**{m:h[m] for m in ('cold_source','cold_spread','source')}}
        s=pd.read_csv(HERE/f'transfer_{b}.csv').replace({'method':{'probcover':'plain'}})
    else:
        x,_,_,e,y,test,truth=pilot.validated(b)
        x,test=pilot.unit(x),pilot.unit(test)
        src=np.load(HERE/f'coherence_{b}.npz')
        pool={'plain':np.load(HERE/f'spread_{b}.npz')['plain'],
              **{m:src[m] for m in ('cold_source','cold_spread','source')}}
        s=pd.concat([pd.read_csv(HERE/f'{m}_{b}.csv') for m in ['spread','coherence']])
    if mutual:
        links=np.load(HERE/f'links_{b}.npz')
        pool={m:pool[m] for m in ['cold_source','plain']}
        pool.update({m:links[m] for m in ['mutual_source','mutual_spread']})
        s=pd.concat([s,pd.read_csv(HERE/f'links_{b}.csv')])
    s=s.set_index(['method','condition','budget'])
    data={}
    for m,ids in pool.items():
        sim=test @ x[ids[:1400]].T
        scores=np.zeros((len(test),len(cases(b))),float)
        for budget in range(100,1401,100):
            sel=ids[:budget]
            idx=sel[sim[:,:budget].argmax(1)]
            for k,c in enumerate(cases(b)):
                check=s.loc[(m,c,budget)]
                assert check.membership_key==pilot.membership(e[sel],y[c][sel])
                correct=y[c][idx]==truth
                assert abs(100*correct.mean()-check.one_nn)<1e-5
                scores[:,k]+=correct
        data[m]=scores*(100/14)
    alternatives=['plain','cold_spread','source']
    if mutual:alternatives=['plain','mutual_spread','cold_source']
    candidate='mutual_source' if mutual else 'cold_source'
    diffs=np.column_stack([data[candidate]-data[m] for m in alternatives])
    bounds=resample(truth,diffs)
    records=[]
    for m in alternatives:
        for c in cases(b):
            k=len(records)
            d=diffs[:,k]
            records.append(dict(bank=b,condition=c,reference=m,images=len(d),gain=d.mean(),lo=bounds[k,0],
                            hi=bounds[k,1],improved=np.sum(d>0),hurt=np.sum(d<0)))
    print(b,records[0],flush=True)
    return records
if __name__=='__main__':
    mutual='--mutual' in sys.argv
    tag='mutual' if mutual else 'transfer'
    d=pd.DataFrame(r for b in BANKS for r in statistics(b,mutual))
    d.to_csv(HERE/f'{tag}_intervals.csv',index=False,float_format='%.7f')
