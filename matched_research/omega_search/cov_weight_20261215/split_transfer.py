"""Use an unchanged two-view weight on three kernels with a matched first batch."""
import hashlib
import sys
import numpy as np
import pandas as pd
from mass_direct import Count, cover, gaussian, geometry, BANKS, HERE, pilot, inputs, sha
from view_split import TwoViews, centered, split, make_kernel

KERNELS=['pc','mh','shared']
WEIGHTS=['unit','instantf','visual_prediction']


def parent(b,k):
    if k=='shared':
        return np.load(HERE/f'immediate_orders_{b}.npz')['now3_directed']
    return np.load(HERE/f'ball_repair_{b}.npz')[k+'_unit']


def run(b):
    x,_,_,_,y,ball,_,near,z,_=inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    f=centered(x)
    prediction=pilot.unit(split(z,f)[1])
    g,_,base=geometry(b,x,ball)
    np.testing.assert_array_equal(base,parent(b,'pc'))
    kernels={'pc':g.astype(np.int32),'shared':make_kernel(b,x,ball,near,z)}
    paths={}
    for k in KERNELS:
        old=parent(b,k)
        for w in WEIGHTS:
            count=Count(z,'unit') if w=='unit' else TwoViews(z,f if w=='instantf' else prediction,'instantf')
            if k=='mh':
                ids=gaussian(b,z,w,old[:100],count=count)
            else:
                ids=cover(kernels[k],z,w,start=() if w=='unit' else old[:100],count=count)
            assert len(ids)==len(np.unique(ids))==2000
            np.testing.assert_array_equal(ids[:100],old[:100])
            if w=='unit':np.testing.assert_array_equal(ids,old)
            paths[k+'_'+w]=ids
            print(b,k,w,len(np.setdiff1d(ids[:1400],old[:1400])),flush=True)
    dest=HERE/f'split_transfer_{b}.npz'
    if dest.exists():
        with np.load(dest) as saved:
            for key,ids in paths.items():np.testing.assert_array_equal(saved[key],ids)
    else:np.savez_compressed(dest,**paths)


def lock():
    records=[]
    for b in BANKS:
        with np.load(HERE/f'split_transfer_{b}.npz') as paths:
            for k in KERNELS:
                for w in WEIGHTS:
                    ids=paths[k+'_'+w]
                    old=parent(b,k)
                    assert len(ids)==len(np.unique(ids))==2000
                    np.testing.assert_array_equal(ids[:100],old[:100])
                    if w=='unit':np.testing.assert_array_equal(ids,old)
                    records.append(dict(bank=b,kernel=k,method=w,order_hash=sha(ids)))
    blob=pd.DataFrame(records).to_csv(index=False).encode()
    dest=HERE/'split_transfer_lock.csv'
    if dest.exists():assert dest.read_bytes()==blob
    else:dest.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
