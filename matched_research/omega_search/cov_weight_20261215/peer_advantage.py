"""One target weight for the unchanged binary and Gaussian gains."""
import sys
import json
import numpy as np
import pandas as pd
from noise_transfer import FIXED,geometry,inputs,pilot,HERE
from relative_gain import BANKS
import max_weight

RULES=['typical','fringe']
METHODS=[f'{name}_{r}' for r in RULES for name in ('pc','warm','mh')]

def advantage(x,near):
    n,k=near.shape
    weights=np.empty(n,np.int64)
    for start in range(0,n,256):
        sl=slice(start,start+256)
        z=x[np.column_stack([np.arange(n)[sl],near[sl]])]
        dots=np.matmul(z,z.transpose(0,2,1))
        own=dots[:,1:,0,None]
        other=dots[:,1:,1:]
        valid=~np.eye(k,dtype=bool)[None,:,:]
        weights[sl]=np.sum(((own>other)*2+(own==other))*valid,axis=(1,2))
    return weights

def pc(g,weight,initial):
    covered=np.zeros(g.shape[0],bool)
    if len(initial):covered[g[initial].indices]=True
    return np.r_[initial,pilot.pick(g,covered,weight,2000-len(initial))].astype(int)

def choose(b,weight):
    engine=max_weight.Continuation(max_weight.CACHE/b)
    ids=np.load(max_weight.CACHE/b/'first.npy')
    for _ in range(19):
        batch,gains=engine.query(weight)
        assert gains.min()>0
        ids=np.r_[ids,batch]
    return ids

def run(b):
    x,test,truth,eligible,y,frozen,_,near,z,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,_,parent=geometry(b,x,frozen)
    assert json.loads((max_weight.CACHE/b/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    mh=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
    np.testing.assert_array_equal(choose(b,np.ones(len(x))),mh)
    np.testing.assert_array_equal(pc(g,np.ones(len(x),np.int64),parent[:100]),parent)
    w=advantage(x,near)
    total=2*near.shape[1]*(near.shape[1]-1)
    assert w.min()>=0 and w.max()<=total
    rows=[]
    paths={'fine_pc':parent,'maxherding':mh}
    for r,omega in zip(RULES,[w,total-w]):
        paths[f'pc_{r}']=pc(g,omega,parent[:0])
        paths[f'warm_{r}']=pc(g,omega,parent[:100])
        paths[f'mh_{r}']=choose(b,omega)
        print(b,r,'acquired',flush=True)
    evaluate('advantage',b,paths,mh,parent,x,test,truth,eligible,y,annotations,weight=w)

def evaluate(tag,b,paths,mh,parent,x,test,truth,eligible,y,annotations,**extras):
    rows=[]
    # The label-independent orders can be scored for every label vector at once.
    for m,ids in paths.items():
        ref=mh if m.startswith('mh_') or m=='maxherding' else parent
        assert len(np.unique(ids))==len(ids)==2000
        if not m.startswith('pc_'):np.testing.assert_array_equal(ref[:100],ids[:100])
        sim=test@x[ids].T
        for n in range(100,2001,100):
            owned=ids[sim[:,:n].argmax(1)]
            changed=len(np.setdiff1d(ids[:n],ref[:n]))
            for c,v in y.items():
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,
                       membership_key=pilot.membership(eligible[ids[:n]],v[ids[:n]]),changed=changed,
                       annotation_sha256=annotations[c][1],one_nn=100*np.mean(v[owned]==truth)))
    pd.DataFrame(rows).to_csv(HERE/f'{tag}_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'{tag}_{b}.npz',**paths,**extras)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
