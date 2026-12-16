"""Ablate every class calculation by simply removing the discount after 100 selections."""
import sys
import hashlib
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,inputs,make_kernel,sha,STEPS,pilot
from direction import lazy,weighted
from noise_report import KEY,controls

def run(b):
    x,_,_,_,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    prev=np.load(HERE/f'immediate_orders_{b}.npz')
    parent=prev['now3_scalar']
    unit=prev['now3_directed']
    np.testing.assert_array_equal(lazy(k,unit[:100],2000),unit)
    a=lazy(k,parent[:100],2000)
    other=weighted(k,z,'unit',parent[:100],weight_fn=lambda z,i,m:np.ones(len(z)))
    np.testing.assert_array_equal(a,other)
    assert len(np.unique(a))==2000 and a.min()>=0 and a.max()<len(x)
    np.savez_compressed(HERE/f'pending_stop_{b}.npz',ids=a)
    print(b,len(np.setdiff1d(a[:1400],parent[:1400])),flush=True)

def lock():
    r=[]
    for b in FIXED:
        ids=np.load(HERE/f'pending_stop_{b}.npz')['ids']
        r.append(dict(bank=b,order_digest=sha(ids)))
    out=pd.DataFrame(r).to_csv(index=False).encode()
    d=HERE/'pending_stop_lock.csv'
    if d.exists():assert d.read_bytes()==out
    else:d.write_bytes(out)
    print('Locked',len(r),hashlib.sha256(out).hexdigest())

def score():
    rows=[]
    digests=pd.read_csv(HERE/'pending_stop_lock.csv').set_index('bank')
    for b in FIXED:
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        a=np.load(HERE/f'pending_stop_{b}.npz')['ids']
        assert sha(a)==digests.loc[b].order_digest
        ref=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        np.testing.assert_array_equal(a[:100],ref[:100])
        sim=test@x[a].T
        for n in STEPS:
            owner=a[sim[:,:n].argmax(1)]
            for c,v in y.items():
                rows.append(dict(bank=b,condition=c,budget=n,one_nn=100*np.mean(v[owner]==truth),
                     seed=0,annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[a[:n]],v[a[:n]]),
                     changed=len(np.setdiff1d(a[:n],ref[:n]))))
    data=pd.DataFrame(rows)
    old=pd.read_csv(HERE/'pending_extension.csv')
    joined=old.merge(data,on=KEY+['seed','annotation_sha256'],validate='one_to_one')
    first=joined[joined.budget.eq(100)]
    assert len(joined)==980 and len(first)==49 and first.membership_key_x.eq(first.membership_key_y).all()
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    data.to_csv(HERE/'pending_stop.csv',index=False,float_format='%.7f')
    q=controls()
    q['originals']=q[['best3','published']].max(axis=1)
    t=joined.query('budget<=1400 and condition=="clean"').merge(q[KEY+['originals']],on=KEY)
    t['vs_guard']=t.one_nn_y-t.one_nn_x
    t['vs_three']=t.one_nn_y-t.originals
    print(t.groupby('bank')[['vs_guard','vs_three']].mean().round(3))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b=='score':score()
        else:run(b)
