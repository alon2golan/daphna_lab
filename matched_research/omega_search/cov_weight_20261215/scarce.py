"""An optional column normalization of the uncertainty mass on shared coverage."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
from consensus import HERE,BANKS,cases,inputs,make_kernel,Probe,pilot,sha,select
from consensus_cpu import history as control

RULES=['confidence','equal']


def adjustment(d,u,m):
    if m=='calibrated':return u,0.
    if m not in RULES:raise ValueError(m)
    a=1-u.mean() if m=='confidence' else 1.
    return u*np.power(d.min()/d,a),a


def generate(b,c):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    assert b in BANKS and c in cases(b)
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    d=np.asarray(k.sum(axis=0)).ravel().astype(float)/1e5
    assert np.all(d>0)
    ref=control(b,c,'calibrated')
    records=[]
    for rule in ['calibrated',*RULES]:
        probe=Probe(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        def signal(graph,ids,unused):
            u=probe.weights('calibrated',ids)
            mul,a=adjustment(d,u,rule)
            probe.rows[-1].update(exponent=a,mean_multiplier=mul.mean(),min_volume=d.min(),max_volume=d.max(),
                                  active=np.sum(mul>5e-6))
            return mul
        a=select(k,z,'live_product',signal)
        assert len(a)==len(np.unique(a))==2000 and len(probe.rows)==19
        np.testing.assert_array_equal(probe.observed,y[c][a[:-100]])
        np.testing.assert_array_equal(a[:100],ref[:100])
        if rule=='calibrated':
            np.testing.assert_array_equal(a,ref)
            print('parent matched',b,c,flush=True)
            continue
        np.savez_compressed(HERE/f'scarce_{b}_{c}_{rule}.npz',ids=a)
        records.extend(dict(row,bank=b,condition=c,method=rule,seed=0,annotation_sha256=ann[c][1],
                            order_digest=sha(a)) for row in probe.rows)
        print(b,c,rule,len(np.setdiff1d(a[:1400],ref[:1400])),flush=True)
    pd.DataFrame(records).to_csv(HERE/f'scarce_probe_{b}_{c}.csv',index=False,float_format='%.10f')


def lock():
    p=pd.concat([pd.read_csv(HERE/f'scarce_probe_{b}_{c}.csv') for b in BANKS for c in cases(b)],ignore_index=True)
    assert len(p)==190 and p.seed.eq(0).all() and p.exponent.between(0,1).all() and p.active.min()>0
    t=pd.read_csv(HERE/'consensus_lock.csv')
    for (b,c,m),v in p.groupby(['bank','condition','method']):
        a=np.load(HERE/f'scarce_{b}_{c}_{m}.npz')['ids']
        assert v.order_digest.eq(sha(a)).all() and len(np.unique(a))==len(a)==2000
        assert v.budget.tolist()==list(range(100,2000,100))
        assert v.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        r=t[t.bank.eq(b)&t.condition.eq(c)&t.method.eq('calibrated')&t.budget.eq(100)].iloc[0]
        assert r.membership_key==v.iloc[0].membership_key and r.temperature==v.iloc[0].temperature
        np.testing.assert_allclose(v.exponent,1-v.mean_uncertainty if m=='confidence' else 1,atol=1e-9)
    blob=p.to_csv(index=False,float_format='%.10f').encode()
    file=HERE/'scarce_lock.csv'
    if file.exists():assert file.read_bytes()==blob
    else:file.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,c,m):
    f=pd.read_csv(HERE/'scarce_lock.csv')
    pin=f[f.bank.eq(b)&f.condition.eq(c)&f.method.eq(m)]
    a=np.load(HERE/f'scarce_{b}_{c}_{m}.npz')['ids']
    assert len(pin)==19 and pin.order_digest.eq(sha(a)).all()
    return a


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(*sys.argv[1:])
