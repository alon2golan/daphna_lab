"""Keep the exact full-pool Gaussian acquisition. Only replace omega."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd

import closer
import max_weight
from noise_transfer import inputs, geometry, HERE, pilot
from peer_diversity import BANKS, sha
from relative_gain import order as reference

CLEAN=['ball_share','closer_share']
NOISY='disputed_share'
NEW=[*CLEAN,NOISY]
PARENTS=['unit','mh_disagreement','relative_votes']


def residuals(engine):
    # Every entry omitted by the initial cache was already below coverage at
    # budget 100. Coverage never decreases. Selected rows contribute zero.
    out=np.zeros(len(engine.coverage),np.float64)
    for start in range(0,len(engine.columns),524288):
        block=slice(start,start+524288)
        j=engine.columns[block]
        gains=np.subtract(engine.values[block],engine.coverage[j],dtype=np.float64)
        np.maximum(gains,0,out=gains)
        out+=np.bincount(j,weights=gains,minlength=len(out))
    return out


def weights(total,mass):
    assert np.isfinite(mass).all() and mass.min()>=0 and total.min()>=0
    w=np.divide(total,mass,out=np.zeros(len(mass)),where=mass>0)
    np.testing.assert_allclose(w*mass,np.where(mass>0,total,0.),rtol=2.e-14)
    return w


def acquire(b,x,g,edges,near,base,method,labels=None):
    assert method in NEW and ((labels is not None)==(method==NOISY))
    engine=max_weight.Continuation(max_weight.CACHE/b)
    ids=base[:100].copy()
    d=np.diff(g.indptr)
    threshold=np.full(len(x),-np.inf,dtype=np.float32)
    best=np.full(len(x),-np.inf)
    owner=np.zeros(len(x),int)
    for n in range(100,2000,100):
        closer.update(g,edges,threshold,ids[-100:])
        if method=='ball_share':
            total=d*~np.isfinite(threshold)
        else:
            total=np.add.reduceat(edges>np.repeat(threshold,d),g.indptr[:-1],dtype=np.int64)
            if method==NOISY:
                s=x@x[ids[-100:]].T
                k=s.argmax(1)
                sim=s[np.arange(len(x)),k]
                owner=np.where(sim>best,k+n-100,owner)
                best=np.maximum(best,sim)
                total*=pilot.weight('pc_every_vote',x,near,None,None,owner,ids,labels[ids])
        total[ids]=0
        w=weights(total,residuals(engine))
        assert w.max()>0 and np.isfinite(w).all()
        batch,gains=engine.query(w,100)
        assert gains.min()>0
        ids=np.r_[ids,batch]
    assert len(ids)==len(np.unique(ids))==2000
    return ids


def build(b):
    assert b in BANKS
    x,_,_,_,y,ball,_,near,_,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,edges,_=geometry(b,x,ball)
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    base=np.load(HERE/f'ball_repair_{b}.npz')['mh_unit']
    np.testing.assert_array_equal(base[:100],np.load(cache/'first.npy'))
    old=np.load(HERE/f'relative_gain_{b}.npz')
    saved={}
    for m in PARENTS:
        a=reference(b,x,near,y['clean'],m,base)
        np.testing.assert_array_equal(a,base if m=='unit' else old['clean_'+m])
        saved[m]=a
        print(b,m,'matched',flush=True)
    for m in CLEAN:
        saved[m]=acquire(b,x,g,edges,near,base,m)
        print(b,m,flush=True)
    for c,v in y.items():
        saved[c]=acquire(b,x,g,edges,near,base,NOISY,v)
        print(b,NOISY,c,flush=True)
    p=HERE/f'ball_share_{b}.npz'
    if p.exists():
        previous=np.load(p)
        for k,v in saved.items():np.testing.assert_array_equal(v,previous[k])
    else:np.savez_compressed(p,**saved)


def paths(b,c):
    data=np.load(HERE/f'ball_share_{b}.npz')
    parent=np.load(HERE/f'relative_gain_{b}.npz')
    out={'maxherding':data['unit'],**{m:parent[c+'_'+m] for m in PARENTS[1:]}}
    if c=='clean':
        for m in PARENTS[1:]:np.testing.assert_array_equal(data[m],out[m])
    out.update({m:data[m] for m in CLEAN})
    out[NOISY]=data[c]
    return out


def lock():
    rows=[]
    for b in BANKS:
        base=np.load(HERE/f'ball_repair_{b}.npz')['mh_unit']
        cs=[s for s in np.load(HERE/f'ball_share_{b}.npz').files if s not in PARENTS+CLEAN]
        assert len(cs)==(9 if b=='imagenet50' else 10)
        for c in cs:
            for m,ids in paths(b,c).items():
                assert len(ids)==len(np.unique(ids))==2000
                np.testing.assert_array_equal(base[:100],ids[:100])
                if m=='maxherding':np.testing.assert_array_equal(base,ids)
                rows.append(dict(bank=b,condition=c,method=m,order_digest=sha(ids),
                            changed=len(np.setdiff1d(ids[:1400],base[:1400]))))
    assert len(rows)==174
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    p=HERE/'ball_share_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:build(sys.argv[1])
