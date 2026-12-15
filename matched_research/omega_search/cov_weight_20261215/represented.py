"""Count peer proposals missing from the observed label set inside each target's ball."""
import sys
import numpy as np
import pandas as pd
from noise_transfer import FIXED, HERE, inputs, geometry, pilot
from support_mass import measure

METHODS=['missing_class','two_limit']

def absent(g,ids,owner,votes,covered,limit=False):
    local=g[ids]
    n=np.bincount(local.indices,minlength=g.shape[0])
    np.testing.assert_array_equal(n>0,covered)
    present=np.zeros((len(n),owner.max()+1),dtype=bool)
    present[local.indices,np.repeat(owner,np.diff(local.indptr))]=True
    missing=(~present[np.arange(len(n))[:,None],votes]).sum(axis=1)
    if limit:
        missing[n>=2]=0
    return missing

def weight(name,x,near,g,covered,current,ids,observed):
    if not len(ids):return np.ones(len(x),np.int64)
    assert name[3:] in METHODS
    _,owner=np.unique(observed,return_inverse=True)
    centers=np.zeros((owner.max()+1,x.shape[1]),dtype=x.dtype)
    np.add.at(centers,owner,x[ids])
    pred=(x@pilot.unit(centers).T).argmax(1)
    return absent(g,ids,owner,pred[near],covered,limit=name=='pc_two_limit')

def run(b,tag='represented',methods=METHODS,make_score=lambda z:weight):
    x,test,truth,eligible,y,frozen,_,near,z,annotations=inputs(b)
    score=make_score(z)
    assert b=='imagenet50' or 'cifar100n' in y
    g,edges,parent=geometry(b,x,frozen)
    controls=pd.read_csv(HERE/f'support_mass_{b}.csv')
    old=np.load(HERE/f'support_mass_{b}.npz')
    rows=controls[controls.method.isin(['fine_pc','disagreement'])].to_dict('records')
    paths={c+'_'+m:old[c+'_'+m] for c in y for m in ['fine_pc','disagreement']}
    for c,v in y.items():
        for m in methods:
            ids=pilot.order('pc_closer_'+m,x,x,near,g,v,parent,edges,score=score)
            paths[c+'_'+m]=ids
            rows.extend(measure(b,c,m,FIXED[b],ids,parent,eligible,v,annotations,x,test,truth))
        print(b,c,len(rows),'checked',flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'{tag}_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'{tag}_{b}.npz',**paths)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
