"""Resample whole test images. Keep nested budgets, features and orders fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
from spread import HERE,RADII
import pilot


def resample(truth, paired, repeats=5000, seed=13013):
    # Each entry is the difference in correctness averaged over all 14 budgets.
    paired=np.asarray(paired,dtype=float)
    assert len(truth)==len(paired) and paired.ndim==2
    rng=np.random.default_rng(seed)
    sims=np.zeros((repeats,paired.shape[1]),float)
    for c in np.unique(truth):
        ids=np.flatnonzero(truth==c)
        for start in range(0,repeats,200):
            size=min(repeats-start,200)
            idx=rng.choice(ids,(size,len(ids)),replace=True)
            sims[start:start+size]+=paired[idx].sum(axis=1)
    return np.quantile(sims/len(truth),[.025,.975],axis=0).T

def measure(bank,candidate='spread'):
    x,_,_,eligible,labels,test,truth=pilot.validated(bank)
    m=pilot.metadata(bank)
    scores=pd.read_csv(HERE/f'spread_{bank}.csv')
    orders=np.load(HERE/f'spread_{bank}.npz')
    other=np.load(HERE/f'nearest_{bank}.npz') if candidate=='nearest_spread' else orders
    if candidate=='nearest_spread':
        scores=pd.concat([scores,pd.read_csv(HERE/f'nearest_{bank}.csv')],ignore_index=True)
    cases=['clean']+(['cifar100n'] if bank!='imagenet50' else [])
    paired=np.zeros((len(truth),len(cases)),float)
    for method,sign in [('plain',-1),(candidate,1)]:
        ids=other['spread'][:1400] if method==candidate else orders['plain'][:1400]
        sim=pilot.unit(test) @ pilot.unit(x)[ids].T
        for b in range(100,1401,100):
            selected=ids[:b]
            pos=selected[sim[:,:b].argmax(1)]
            for j,c in enumerate(cases):
                y=labels[c]
                correct=(y[pos]==truth)
                row=scores[scores.condition.eq(c)&scores.method.eq(method)&scores.budget.eq(b)].iloc[0]
                assert row.membership_key==pilot.membership(eligible[selected],y[selected])
                assert row.annotation_sha256==m['annotations'][c][1]
                assert abs(row.one_nn-100*correct.mean())<1e-5
                paired[:,j]+=sign*correct
    paired*=100/14
    bounds=resample(truth,paired)
    results=[]
    for j,c in enumerate(cases):
        rows=scores[scores.condition.eq(c)&scores.budget.le(1400)]
        val=rows.pivot(index='budget',columns='method',values='val_nn')
        results.append(dict(bank=bank,condition=c,images=len(truth),gain=paired[:,j].mean(),
                            lower=bounds[j,0],upper=bounds[j,1],validation=(val[candidate]-val.plain).mean(),
                            improved=int((paired[:,j]>0).sum()),hurt=int((paired[:,j]<0).sum())))
    return results

if __name__=='__main__':
    import sys
    cand='nearest_spread' if '--nearest' in sys.argv else 'spread'
    df=pd.DataFrame(r for b in RADII for r in measure(b,cand))
    print(df.to_string(index=False))
    df.to_csv(HERE/f'{cand}_uncertainty.csv',index=False,float_format='%.6f')
