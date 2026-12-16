"""Check what a graph overlap predicts using only returned labels on a frozen trajectory."""
import sys
import numpy as np
import pandas as pd
from evidence import HERE, BANKS, inputs, pilot, cases
from mass_balance import history


def profile(b):
    x,_,_,e,y,_,_,_,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    ids=history(b,'now3')
    archive=pd.read_csv(HERE/'mass_shrink_trials.csv').query("bank==@b and method=='now3'")
    bins=np.r_[0,.001,.01,.05,.1,.2,.4,.6,.8,.9,.99,1.00001]
    rows=[]
    for n in (200,500,1000,1400):
        a=ids[:n]
        i,j=np.triu_indices(n,k=1)
        q=(z[a].astype(float) @ z[a].T)[i,j]**2
        ix=np.searchsorted(bins,q,'right')-1
        for c in cases(b):
            labels=y[c][a]
            key=pilot.membership(e[a],labels)
            ref=archive[archive.budget.eq(n)&archive.condition.eq(c)].iloc[0]
            assert key==ref.membership_key and ann[c][1]==ref.annotation_sha256
            same=labels[i]==labels[j]
            for k in np.unique(ix):
                use=ix==k
                rows.append(dict(bank=b,budget=n,condition=c,membership_key=key,
                           annotation_sha256=ann[c][1],low=bins[k],count=use.sum(),
                           overlap=q[use].mean(),agreement=same[use].mean()))
    return rows


if __name__=='__main__':
    v=pd.DataFrame([row for b in BANKS for row in profile(b)])
    v.to_csv(HERE/'agreement_audit.csv',index=False,float_format='%.9f')
    print(v.query("condition=='clean' and budget==1400").pivot(index='low',columns='bank',
              values=['count','overlap','agreement']).round(3).to_string())
