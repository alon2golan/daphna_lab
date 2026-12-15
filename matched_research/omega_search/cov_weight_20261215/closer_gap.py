"""Transfer a normalized MaxHerding weight to the fixed closer-vote selector."""
import sys
import numpy as np
import pandas as pd
from noise_transfer import FIXED, HERE, geometry, inputs, pilot, score

GAPS=['gap_divide','gap_multiply']

def rescale(disagreement,gap,mode):
    assert np.isfinite(gap).all() and np.all((gap>=0)&(gap<=1))
    if mode=='pc_gap_divide':
        weight=np.divide(disagreement,gap,out=np.zeros(len(gap)),where=gap>0)
    elif mode=='pc_gap_multiply':
        weight=disagreement*gap
    else:raise ValueError(mode)
    # The bound keeps exact signed 64-bit sums over a whole ball.
    assert weight.max()*len(weight)*100000 < 2**63
    return np.rint(100000*weight).astype(np.int64)

def run(b):
    x,test,truth,eligible,y,frozen,_,near,_,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,sim,parent=geometry(b,x,frozen)
    paths={}
    rows=[]
    def weight(name,z,peers,a,covered,current,ids,obs):
        d=pilot.weight('pc_every_vote',z,peers,a,covered,current,ids,obs)
        if not len(ids):return d
        cosine=np.empty(len(z),np.float32)
        for start in range(0,len(z),1024):
            sl=slice(start,start+1024)
            cosine[sl]=np.einsum('ij,ij->i',z[sl],z[ids[current[sl]]],optimize=False)
        gap=-np.expm1(-2*np.maximum(0.,1.-cosine.astype(np.float64)))
        gap[ids]=0
        return rescale(d,gap,name)
    for c,v in y.items():
        for m in GAPS:
            ids=pilot.order('pc_closer_'+m,x,x,near,g,v,parent,sim,score=weight)
            paths[c+'_'+m]=ids
            rows.extend(score(b,c,m,FIXED[b],ids,parent,eligible,v,annotations,x,test,truth))
            print(b,c,m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'noise_gap_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'noise_gap_{b}.npz',**paths)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
