"""Update the support for each target immediately after selecting one training image."""
from heapq import heapify,heappop,heappush
import sys
import hashlib
import numpy as np
import pandas as pd
from radius_mixture import HERE,FIXED,inputs,radii,build,mean_ball,kernels,weighted,RADII,sha,RULES

TESTS=['now3','now1']
def immediate(k,z,limit=2000,normalizer=None,features=None,similarity=None,source_scale=None):
    assert k.has_canonical_format and (k.data>=0).all() and np.issubdtype(k.dtype,np.integer)
    z=np.ascontiguousarray(z,dtype=np.float64)
    n=len(z)
    assert k.shape==(n,n) and limit<=n
    if normalizer is not None:
        assert normalizer.shape==(n,) and np.isfinite(normalizer).all() and normalizer.min()>0
    if source_scale is not None:
        assert source_scale.shape==(n,) and np.isfinite(source_scale).all() and source_scale.min()>0
    if features is not None:
        assert len(features)==n and normalizer is None
        features=np.ascontiguousarray(features,dtype=np.float32)
    cover=np.zeros(n,np.int64)
    m=np.zeros(n)
    weights=np.full(n,100000,dtype=np.int64)
    upper=np.asarray(k.sum(axis=1)).ravel().astype(np.int64)*100000
    queue=[(-int(gain),i,0) for i,gain in enumerate(upper)]
    heapify(queue)
    ids=[]
    for step in range(limit):
        while True:
            neg,i,t=heappop(queue)
            sl=slice(*k.indptr[i:i+2])
            targets=k.indices[sl]
            if t==step:break
            gain=int(np.maximum(k.data[sl]-cover[targets],0)@weights[targets])
            assert 0<=gain<=-neg
            heappush(queue,(-gain,i,step))
        ids.append(i)
        cover[targets]=np.maximum(cover[targets],k.data[sl])
        a=z@z[i]
        if similarity is None:
            overlap=np.square(a)
            if features is not None:
                overlap=(overlap+np.square((features@features[i]).astype(float)))/2
        else:
            f=None if features is None else (features@features[i]).astype(float)
            overlap=similarity(a,f)
            assert overlap.shape==m.shape and np.min(overlap)>=0
        if source_scale is not None:
            overlap*=source_scale[i]
        m+=overlap
        denominator=m if normalizer is None else m/normalizer
        weights=np.rint(100000/(1+denominator)).astype(np.int64)
    return np.asarray(ids)

def generate(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    mix=np.load(HERE/f'mix_orders_{b}.npz')
    old=np.load(HERE/f'scale_{b}.npz')
    batch=np.load(HERE/f'direction_{b}.npz' if RADII[b]==FIXED[b] else HERE/f'direction_anchor_{b}.npz')
    paths={}
    for tag in TESTS:
        if tag=='now1':
            g=frozen
            native=old[f'plain_{RADII[b]}']
            shared=old[f'cold_source_{RADII[b]}']
            before=batch['directed_scalar']
        else:
            grid=list(radii(b))
            g=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,frozen)
            g.data/=3
            native,shared,before=[mix['average3_'+m] for m in RULES]
        _,k=next(kernels(g,near,z))
        np.testing.assert_array_equal(weighted(k,z,'scalar',shared[:100]),before)
        order=immediate(k,z)
        assert len(order)==len(np.unique(order))==2000 and order[0]==shared[0]
        paths.update({tag+'_'+m:p for m,p in zip(RULES,[native,shared,order])})
        print(b,tag,'first batch changed',len(np.setdiff1d(order[:100],shared[:100])),flush=True)
        del k,g
    np.savez_compressed(HERE/f'immediate_orders_{b}.npz',**paths)

def lock():
    records=[]
    for b in FIXED:
        paths=np.load(HERE/f'immediate_orders_{b}.npz')
        for name in TESTS:
            for m in RULES:
                ids=paths[name+'_'+m]
                records.append(dict(bank=b,geometry=name,method=m,radius=RADII[b]/1000 if name=='now1' else None,digest=sha(ids)))
    out=pd.DataFrame(records).to_csv(index=False,float_format='%.12f').encode()
    dest=HERE/'immediate_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(records),hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:generate(b)
