"""Verify exactly where uncertainty enters the greedy scores and inspect every prefix."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import endpoint as study
from consensus import HERE,BANKS,cases,pilot,select
from consensus_cpu import history


def dense():
    # Compare every selected index with the explicit matrix expression.
    # Include refreshes that increase a previously downweighted center's gain.
    for seed in range(12):
        rng=np.random.default_rng(seed)
        size,width,limit,batch=37,8,33,6
        z=rng.standard_normal((size,width))
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        k=rng.integers(0,100001,size=(size,size))
        k[k<65000]=0
        np.fill_diagonal(k,100000)
        u={n:rng.uniform(0,1,size) for n in range(batch,limit,batch)}
        for n,v in u.items():
            v[:3]=(0,1,0) if (n//batch)%2 else (1,0,1)
        if seed==0:
            for a in u.values():a.fill(1)
        if seed==1:
            for a in u.values():a.fill(0)
        for rule in ['calibrated',*study.RULES]:
            calls=[]
            def evidence(z,ids,unused):
                calls.append(ids.copy())
                return u[len(ids)]
            transform=None if rule=='calibrated' else lambda a:study.factors(rule,a)
            actual=select(csr_matrix(k),z,'live_product',evidence,limit=limit,batch=batch,endpoints=transform)
            chosen=[]
            q=np.square(z@z.T)
            for tick in range(limit):
                multiplier=np.ones(size) if tick<batch else u[(tick//batch)*batch]
                if rule=='calibrated':center,target=np.ones(size),multiplier
                elif rule=='center_unc':center,target=multiplier,np.ones(size)
                else:center=target=np.sqrt(multiplier)
                weights=np.rint(100000*target/(1+q[chosen].sum(axis=0))).astype(np.int64)
                remaining=np.maximum(0,k-k[chosen].max(axis=0,initial=0))
                gains=(remaining@weights)*center
                gains[chosen]=-1
                chosen.append(int(gains.argmax()))
            np.testing.assert_array_equal(chosen,actual)
            assert len(calls)==len(u)
            for n,prefix in zip(u,calls):
                np.testing.assert_array_equal(prefix,actual[:n])
    print('36 dense acquisition paths and all evidence prefixes matched')


def check():
    study.lock()
    trials=pd.read_csv(HERE/'endpoint_trials.csv')
    assert len(trials)==300
    changed=0
    for b in BANKS:
        d=pd.read_csv(HERE/f'endpoint_profile_{b}.csv')
        lock=pd.read_csv(HERE/'consensus_lock.csv').query("method=='calibrated'")
        assert len(d)==13*len(cases(b)) and d.targets.between(0,1).all()
        pins=d.merge(lock,left_on=['bank','condition','start','membership_key','annotation_sha256'],
                     right_on=['bank','condition','budget','membership_key','annotation_sha256'],validate='one_to_one')
        assert len(pins)==len(d)
        for c in cases(b):
            parent=history(b,c,'calibrated')
            for m in study.RULES:
                a=study.history(b,c,m)
                np.testing.assert_array_equal(parent[:100],a[:100])
                assert not np.array_equal(parent,a)
                t=trials[trials.bank.eq(b)&trials.condition.eq(c)&trials.method.eq(m)]
                assert len(t)==20 and t.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
                for r in t.itertuples():
                    assert r.changed==len(np.setdiff1d(a[:r.budget],parent[:r.budget]))
                    changed+=int(r.changed>0)
    print('Verified ten acquisition histories. Changed memberships',changed,'of 200.')


if __name__=='__main__':
    dense()
    check()
