"""Training-only diagnostic of how readily past classes can be predicted from other directions."""
import numpy as np
import pandas as pd
from class_votes import inputs,FIXED,HERE,cases

def loo(z,ids,v):
    z=z[ids].astype(np.float64)
    s=(z@z.T)**2
    np.fill_diagonal(s,0)
    vote=s@np.eye(z.shape[1])[v]
    return (vote.argmax(1)==v)&(vote.max(1)>0)

if __name__=='__main__':
    table=[]
    for b in FIXED:
        x,_,_,eligible,y,_,_,_,z,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        parent=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        for n in (100,200,300,500,800,1000,1400):
            a=parent[:n]
            for c in cases(b):
                score=loo(z,a,y[c][a]).mean()
                table.append(dict(bank=b,budget=n,condition=c,accuracy=score,annotation_sha256=ann[c][1]))
        print(b,flush=True)
    data=pd.DataFrame(table)
    data.to_csv(HERE/'class_predictability.csv',index=False)
    print(data.pivot(index=['condition','bank'],columns='budget',values='accuracy').round(3))
