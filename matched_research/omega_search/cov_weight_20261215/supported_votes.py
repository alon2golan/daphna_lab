"""Change when support is updated, then how much the available evidence counts."""
from heapq import heapify,heappush,heappop
import hashlib
import sys
import numpy as np
import pandas as pd
from evidence import HERE,BANKS,inputs,make_kernel,centered,sha,pilot,cases,Evidence
from grid_validation import validation
from scipy.linalg import cho_factor,cho_solve

METHODS=['live_product','supported']


def factor(rule,u,s):
    if rule=='live_product':
        return u
    if rule=='supported':
        return (1+s*u)/(1+s)
    raise ValueError(rule)


def select(k,z,rule,evidence,limit=2000,batch=100,overlap=None,discount=None,endpoints=None,increment=None):
    """Current coverage and support update after each pick. Only completed batches enter u."""
    assert k.has_canonical_format and k.data.min()>=0 and np.issubdtype(k.dtype,np.integer)
    z=np.ascontiguousarray(z,dtype=np.float64)
    assert len(z)==k.shape[0]==k.shape[1] and limit<=len(z)
    ids=[]
    claimed=np.zeros(len(z),np.int64)
    available=np.ones(len(z),bool)
    support=np.zeros(len(z))
    mul=np.ones(len(z))
    center=None
    def score(i,gain):
        return int(gain) if center is None else float(center[i])*int(gain)
    def weights():
        value=mul/(1+support) if discount is None or tick<batch else discount(mul,support)
        return np.rint(100000*value).astype(np.int64)
    for tick in range(limit):
        if tick%batch==0:
            if tick:
                mul=factor(rule,evidence(z,np.asarray(ids),'feature'),support)
                assert np.all((0<=mul)&(mul<=1))
                if endpoints is not None:
                    assert rule=='live_product' and overlap is None and discount is None
                    center,mul=endpoints(mul)
                    assert center.shape==mul.shape==support.shape
                    assert np.all((0<=center)&(center<=1)) and np.all((0<=mul)&(mul<=1))
                if overlap is not None:
                    assert rule=='live_product'
                    support=overlap.rebuild(z,np.asarray(ids))
            # A new vote can increase the weight, so reset the heap on every label reveal.
            w=weights()
            gains=np.maximum(k.data-claimed[k.indices],0)*w[k.indices]
            upper=np.add.reduceat(gains,k.indptr[:-1])
            heap=[(-score(i,upper[i]),int(i),tick) for i in np.flatnonzero(available)]
            heapify(heap)
        while True:
            neg,i,last=heappop(heap)
            s=slice(*k.indptr[i:i+2])
            t=k.indices[s]
            if last==tick:
                break
            gain=score(i,np.maximum(k.data[s]-claimed[t],0)@w[t])
            assert 0<=gain<=-neg
            heappush(heap,(-gain,i,tick))
        ids.append(i)
        available[i]=False
        claimed[t]=np.maximum(claimed[t],k.data[s])
        delta=np.square(z@z[i])
        if increment is not None:
            delta=increment(i,delta)
            assert delta.shape==support.shape and delta.min()>=0
        elif overlap is not None and tick>=batch:
            delta*=overlap.coefficient(i)
        support+=delta
        w=weights()
    return np.asarray(ids)


def generate(b,extra=False):
    stem="supported_extra" if extra else "supported"
    x,_,_,_,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    assert np.diff(k.indptr).min()>0
    ref=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    replay=select(k,z,'live_product',lambda *_:np.ones(len(x)))
    np.testing.assert_array_equal(replay,ref)
    f=centered(x)
    paths={}
    rows=[]
    for c in y:
        if (c in cases(b))==extra:
            continue
        for m in ([winner()] if extra else METHODS):
            a=select(k,z,m,Evidence(f,lambda ix:y[c][ix]))
            assert len(a)==len(np.unique(a))==2000
            np.testing.assert_array_equal(a[:100],ref[:100])
            paths[c+'_'+m]=a
            rows.append(dict(bank=b,condition=c,method=m,seed=0,annotation_sha256=ann[c][1],order_digest=sha(a)))
            print(b,c,m,len(np.setdiff1d(a[:1400],ref[:1400])),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'{stem}_pins_{b}.csv',index=False)
    np.savez_compressed(HERE/f'{stem}_orders_{b}.npz',**paths)


def lock(extra=False):
    stem="supported_extra" if extra else "supported"
    t=pd.concat([pd.read_csv(HERE/f'{stem}_pins_{b}.csv') for b in BANKS])
    assert len(t)==(24 if extra else 10) and not t.duplicated(['bank','condition','method']).any()
    for r in t.itertuples():
        with np.load(HERE/f'{stem}_orders_{r.bank}.npz') as a:
            assert sha(a[r.condition+'_'+r.method])==r.order_digest
    blob=t.to_csv(index=False).encode()
    p=HERE/f'{stem}_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def order(b,c,m):
    stem='supported' if c in cases(b) else 'supported_extra'
    pins=pd.read_csv(HERE/f'{stem}_lock.csv').set_index(['bank','condition','method'])
    r=pins.loc[b,c,m]
    with np.load(HERE/f'{stem}_orders_{b}.npz') as saved:
        a=saved[c+'_'+m]
    assert sha(a)==r.order_digest
    return a,r.annotation_sha256


def check(b):
    x,_,_,eligible,y,_,_,_,z,ann=inputs(b)
    q,truth=validation(b,eligible)
    xc=centered(x)
    test=pilot.unit(q-x.mean(axis=0,dtype=np.float64).astype('f'))
    rows=[]
    old=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    for c in cases(b):
        for m in ['now3',*METHODS]:
            if m=='now3':
                ids=old
            else:
                ids,digest=order(b,c,m)
                assert ann[c][1]==digest
            sim=q@x[ids[:1400]].T
            gram=xc[ids[:1400]].astype(float)
            gram=gram@gram.T
            gram.flat[::1401]+=1
            labels=np.eye(z.shape[1])[y[c][ids[:1400]]]
            for n in range(100,1401,100):
                a=ids[:n]
                owner=a[sim[:,:n].argmax(1)]
                alpha=cho_solve(cho_factor(gram[:n,:n],check_finite=False),labels[:n],check_finite=False)
                fitted=xc[a].T@alpha.astype('f')
                rows.append(dict(bank=b,condition=c,method=m,budget=n,seed=0,
                      annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[a],y[c][a]),
                      one_nn=100*np.mean(y[c][owner]==truth),linear=100*np.mean((test@fitted).argmax(1)==truth)))
    pd.DataFrame(rows).to_csv(HERE/f'supported_validation_{b}.csv',index=False,float_format='%.8f')


def winner(show=False):
    t=pd.concat([pd.read_csv(HERE/f'supported_validation_{b}.csv') for b in BANKS])
    assert len(t)==210
    p=t[t.condition.eq('clean')].groupby(['bank','method'])[['one_nn','linear']].mean().mean(axis=1).unstack()
    d=p[METHODS].sub(p.now3,axis=0)
    w=d.min().idxmax()
    if show:print(d.round(3),w)
    return w


if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='lock':lock()
        elif key=='extra_lock':lock(True)
        elif key.startswith('extra_'):
            assert key[6:] in BANKS
            generate(key[6:],True)
        elif key=='rank':winner(True)
        elif key.startswith('valid_'):check(key[6:])
        else:
            assert key in BANKS
            generate(key)
