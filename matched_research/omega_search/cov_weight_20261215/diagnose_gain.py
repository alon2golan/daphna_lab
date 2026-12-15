"""Retrospective diagnostic only. No oracle-dependent variables reach acquisition."""
import sys

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

import closer
from pilot import HERE,validated,CACHE,digest,R85,unit


def diagnostic(bank):
    x,near,g,eligible,labels,_,_=validated(bank)
    x=unit(x)
    if bank=='imagenet50':
        path=CACHE/'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert digest(path)==R85
        g=load_npz(path).astype(bool).tocsr()
    g.sort_indices()
    sim=closer.distances(bank,g,x)
    ids=np.load(HERE/bank/'orders/clean/unit.npz')['local']
    true=labels['clean']
    k=50 if bank=='imagenet50' else 100
    current=np.zeros(len(x),int)
    best=np.full(len(x),-np.inf)
    rows=[]
    for b in range(100,1401,100):
        batch=ids[b-100:b]
        dot=x@x[batch].T
        i=dot.argmax(1)
        z=dot[np.arange(len(x)),i]
        current=np.where(z>best,batch[i],current)
        best=np.maximum(best,z)
        covered=np.zeros(len(x),bool)
        covered[g[ids[:b]].indices]=True
        if b not in (100,400,800,1400):continue
        # Each target has one exposure per available candidate that covers it.
        targets=np.repeat(np.arange(len(x)),np.diff(g.indptr))
        keep=(~covered[targets]) & (targets!=g.indices)
        j=targets[keep]
        i=g.indices[keep]
        for c in ['clean','sym40','asym50','cifar100n']:
            if c not in labels:continue
            ann=labels[c]
            guess=ann[current]
            occupancy=np.bincount(guess,minlength=k)[guess]*k/len(x)
            owner=np.bincount(current,minlength=len(x))[current]*b/len(x)
            backup=(guess[near]!=guess[:,None]).mean(axis=1)
            same=(guess[j]==true[j])
            new=(ann[i]==true[j])
            for key,signal in [('occupancy',occupancy),('owner',owner),('disagree',backup),('distance',1-best)]:
                cut=np.quantile(signal[j],[.25,.75])
                for part,sub in [('low',signal[j]<=cut[0]),('high',signal[j]>=cut[1])]:
                    rows.append(dict(bank=bank,condition=c,budget=b,attribute=key,quartile=part,
                                     old=same[sub].mean()*100,new=new[sub].mean()*100,
                                     improvement=100*(new[sub].mean()-same[sub].mean())))
    d=pd.DataFrame(rows)
    d.to_csv(HERE/f'cross_gain_{bank}.csv',index=False,float_format='%.5f')
    print(d[d.condition=='clean'].groupby(['attribute','quartile'])[['old','new','improvement']].mean().round(1))


if __name__=='__main__':diagnostic(sys.argv[1])
