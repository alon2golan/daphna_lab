"""Change how strongly classifier confidence permits discounting a selected direction."""
import sys
import hashlib
import numpy as np
import pandas as pd
from consensus import Probe,HERE,BANKS,cases,pilot,inputs,make_kernel,sha,select
from consensus_cpu import history as control

RULES=['resolved','switch']


def discount(method,u,m):
    if method=='resolved':return 1/(1+m*(1-u))
    if method=='switch':return u+(1-u)/(1+m)
    raise ValueError(method)


def generate(b,c,methods,study='resolved',endpoints=None,probe_class=None):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    assert b in BANKS and c in cases(b)
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    parent=control(b,c,'calibrated')
    for rule in methods:
        probe=(probe_class or Probe)(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        def signal(graph,ids,unused):
            return probe.weights(rule if probe_class else 'calibrated',ids)
        options={}
        if rule!='calibrated' and probe_class is None:
            if endpoints is None:options['discount']=lambda u,m:discount(rule,u,m)
            else:options['endpoints']=lambda u:endpoints(rule,u)
        a=select(k,z,'live_product',signal,**options)
        assert len(a)==len(np.unique(a))==2000 and len(probe.rows)==19
        np.testing.assert_array_equal(probe.observed,y[c][a[:-100]])
        np.testing.assert_array_equal(a[:100],parent[:100])
        if rule=='calibrated':
            np.testing.assert_array_equal(a,parent)
            print('calibrated replay verified',b,c,flush=True)
            continue
        np.savez_compressed(HERE/f'{study}_{b}_{c}_{rule}.npz',ids=a)
        t=pd.DataFrame(probe.rows).assign(bank=b,condition=c,method=rule,seed=0,
                         annotation_sha256=ann[c][1],order_digest=sha(a))
        t.to_csv(HERE/f'{study}_probe_{b}_{c}_{rule}.csv',index=False,float_format='%.10f')
        print(b,c,rule,len(np.setdiff1d(a[:1400],parent[:1400])),flush=True)


def lock(study='resolved',rules=RULES):
    p=pd.concat([pd.read_csv(HERE/f'{study}_probe_{b}_{c}_{m}.csv')
                 for b in BANKS for c in cases(b) for m in rules],ignore_index=True)
    assert len(p)==95*len(rules) and p.seed.eq(0).all()
    t=pd.read_csv(HERE/'consensus_lock.csv')
    for (b,c,m),v in p.groupby(['bank','condition','method']):
        a=np.load(HERE/f'{study}_{b}_{c}_{m}.npz')['ids']
        assert v.order_digest.eq(sha(a)).all() and len(np.unique(a))==len(a)==2000
        assert v.budget.tolist()==list(range(100,2000,100))
        assert v.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        r=t[t.bank.eq(b)&t.condition.eq(c)&t.method.eq('calibrated')&t.budget.eq(100)].iloc[0]
        assert r.membership_key==v.iloc[0].membership_key and r.temperature==v.iloc[0].temperature
        np.testing.assert_allclose(r.mean_uncertainty,v.iloc[0].mean_uncertainty,atol=1e-8)
    blob=p.to_csv(index=False,float_format='%.10f').encode()
    file=HERE/f'{study}_lock.csv'
    if file.exists():assert file.read_bytes()==blob
    else:file.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,c,m,study='resolved'):
    f=pd.read_csv(HERE/f'{study}_lock.csv')
    pin=f[f.bank.eq(b)&f.condition.eq(c)&f.method.eq(m)]
    a=np.load(HERE/f'{study}_{b}_{c}_{m}.npz')['ids']
    assert len(pin)==19 and pin.order_digest.eq(sha(a)).all()
    return a


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(*sys.argv[1:3],sys.argv[3:] or ['calibrated',*RULES])
