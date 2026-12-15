"""Separate factorial diagnostic. Do not change primary all-label comparisons."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pilot import HERE, validated, unit, local, CASE, metadata, ABL, membership

BUDGETS = (100,200,400,800,1400)
METHODS = ('unit','pc_reopen_direct','pc_every_vote')
CASES = ('sym20','sym40','sym50','clean','cifar100n')


def masks(z, ids, labels):
    # Rank of the first same-label peer among all other labeled images.
    score = z[ids] @ z[ids].T
    np.fill_diagonal(score,-np.inf)
    same = labels[:,None]==labels[None,:]
    np.fill_diagonal(same,False)
    n = same.sum(1)
    best = np.where(same,score,-np.inf).max(1)
    r = 1 + (score > best[:,None]).sum(1)
    # Exact probability that a random placement of n matching labels hits one of the top r.
    miss = np.ones(len(n))
    for k in range(int(n.max())):
        miss *= np.where(n>k, np.maximum(0,1-r/(len(n)-1-k)), 1)
    yield 'all', np.ones(len(ids),dtype=bool)
    for alpha in (.01,.05,.10,.25):
        keep = (n>0) & ((1-miss)<=alpha)
        yield f'rank_{alpha}', keep if keep.any() else np.ones(len(ids),bool)
    # Second test, compare same-class similarity to a label-independent robust location and scale.
    np.fill_diagonal(score,0)
    std = score.std(1)
    for k in (1.5,2.,2.5,3.):
        keep = best>score.mean(1)+k*std
        yield f'z_{k}', keep if keep.any() else np.ones(len(ids),bool)


def run(bank):
    x,_,_,eligible,labels,test,truth=validated(bank)
    full=np.load(local(CASE[bank][1]),mmap_mode='r')
    meta=metadata(bank)
    clean=np.load(local(Path(meta['annotations']['clean'][0])))
    val=np.setdiff1d(np.arange(len(full)),eligible)
    query=unit(np.r_[full[val],test])
    target=np.r_[clean[val],truth]
    features={'raw':unit(x),'local':unit(np.load(ABL/'class_metric/cache'/bank/'L_unit_x.npy'))}
    rows=[]
    for c in CASES:
        if c not in labels:continue
        for arm in METHODS:
            path=HERE/bank/'orders'/c/f'{arm}.npz'
            with np.load(path) as h:
                order=h['local']
                np.testing.assert_array_equal(eligible[order], h['rows'])
                np.testing.assert_array_equal(labels[c][order], h['known'])
            scores=query @ features['raw'][order[:max(BUDGETS)]].T
            for b in BUDGETS:
                order_b=order[:b]
                y=labels[c][order_b]
                for space,z in features.items():
                    for rule,keep in masks(z,order_b,y):
                        if rule=='all' and space!='raw':continue
                        ids=order_b[keep]
                        nn=np.argmax(scores[:,:b][:,keep],1)
                        correct=y[keep][nn]==target
                        rows.append(dict(bank=bank,condition=c,method=arm,seed=0,budget=b,
                            annotation_sha256=meta['annotations'][c][1],membership_key=membership(eligible[order_b],y),
                            fitted_hash=membership(eligible[ids],y[keep]),kept=len(ids),rule=rule,space=space,
                            val_nn=100*correct[:len(val)].mean(),one_nn=100*correct[len(val):].mean()))
            print(bank,c,arm,flush=True)
    pd.DataFrame(rows).to_csv(HERE/bank/'peer.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    for b in ('byol','simclr','imagenet50'):run(b)
