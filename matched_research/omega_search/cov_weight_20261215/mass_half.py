"""Refit only training geometry on two disjoint pools and replay their exact parent."""
import sys
import hashlib
import pandas as pd
import numpy as np

import half_pool as hp
from half_pool import data,pilot,HERE,BANKS,LIMIT,sha,STEPS
from half_pool_score import KEY,FIXED,radii,validation
from mass_balance import product,immediate
from mass_shrink import multiplier

RULES=['dimension','source','midpoint']


def generate(b,h):
    raw,eligible,y=data(b,h)
    x=np.ascontiguousarray(pilot.unit(raw),dtype='f')
    n=len(x)
    near=np.empty((n,13),dtype=np.int32)
    for s in range(0,n,192):
        t=min(n,s+192)
        dot=x[s:t]@x.T
        np.fill_diagonal(dot[:,s:t],-np.inf)
        near[s:t]=np.argpartition(-dot,12,axis=1)[:,:13]
    edge=hp.build(x,list(radii(b)))
    balls=hp.mean_ball(edge,[3,4,5],4,hp.graph(edge,4))
    balls.data/=3
    z,_,_=hp.graph_basis(near,50 if b=='imagenet50' else 100)
    k=next(hp.kernels(balls,near,z))[1]
    base=immediate(k,z,limit=LIMIT)
    old=np.load(HERE/f'half_pool_{b}_{h}.npz')
    np.testing.assert_array_equal(base,old['now3'])
    np.testing.assert_array_equal(eligible,old['eligible'])
    z=np.ascontiguousarray(z,dtype=float)
    e=product(z,np.ones(n))*z.shape[1]/n
    result={}
    for m,f in [('dimension',multiplier(e,'dimension')),('source',1/e),('midpoint',.5+.5/e)]:
        a=immediate(k,z,source_scale=f,limit=LIMIT)
        assert a[0]==base[0] and len(a)==len(np.unique(a))==LIMIT
        result[m]=a
        print(b,h,m,round(1/e.mean(),3),len(np.setdiff1d(a,base)),flush=True)
    np.savez_compressed(HERE/f'mass_half_{b}_{h}.npz',rho=1/e.mean(),**result)


def lock():
    records=[]
    for b in BANKS:
        halves=[]
        for h in [0,1]:
            _,e,y=data(b,h)
            halves.append(e)
            pin=np.load(HERE/f'mass_half_{b}_{h}.npz')
            for m in RULES:
                a=pin[m]
                assert len(a)==len(np.unique(a))==LIMIT and a.min()>=0 and a.max()<len(e)
                for c in y:
                    records.append(dict(bank=b,half=h,method=m,condition=c,rho=float(pin['rho']),
                                  eligible_sha=sha(e),order_digest=sha(a),
                                  annotation_sha256=pilot.metadata(b)['annotations'][c][1]))
        assert not np.intersect1d(*halves).size
        np.testing.assert_array_equal(np.sort(np.r_[*halves]),np.sort(pilot.validated(b)[3]))
    assert len(records)==30
    blob=pd.DataFrame(records).to_csv(index=False,float_format='%.12f').encode()
    p=HERE/'mass_half_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def evaluate(b):
    _,_,_,eligible,_,test,truth=pilot.validated(b)
    val,targets=validation(b,eligible)
    query=np.vstack([pilot.unit(test),val])
    pins=pd.read_csv(HERE/'mass_half_lock.csv')
    records=[]
    for h in [0,1]:
        raw,rows,y=data(b,h)
        x=np.ascontiguousarray(pilot.unit(raw),dtype='f')
        for m in RULES:
            a=np.load(HERE/f'mass_half_{b}_{h}.npz')[m]
            sim=query@x[a].T
            for c,v in y.items():
                pin=pins[pins.bank.eq(b)&pins.condition.eq(c)&pins.half.eq(h)&pins.method.eq(m)].iloc[0]
                assert sha(a)==pin.order_digest and sha(rows)==pin.eligible_sha
                assert pin.annotation_sha256==pilot.metadata(b)['annotations'][c][1]
                for n in STEPS:
                    ids=a[:n]
                    pred=v[ids[sim[:,:n].argmax(axis=1)]]
                    records.append(dict(bank=b,condition=c,half=h,method=m,budget=n,seed=0,pool_seed=hp.SEED,
                           eligible_sha=pin.eligible_sha,membership_key=pilot.membership(rows[ids],v[ids]),
                           annotation_sha256=pin.annotation_sha256,one_nn=100*np.mean(pred[:len(test)]==truth),
                           validation=100*np.mean(pred[len(test):]==targets)))
    return records


def score():
    t=pd.DataFrame([row for b in BANKS for row in evaluate(b)])
    old=pd.read_csv(HERE/'half_pool_trials.csv')
    q=pd.concat([old,t],ignore_index=True)
    assert len(t)==420 and len(q)==2240 and not q.duplicated(KEY+['method']).any()
    assert q.groupby(KEY[:3])[['eligible_sha','annotation_sha256','pool_seed','seed']].nunique().eq(1).all().all()
    records=[]
    for metric in ['one_nn','validation']:
        for (b,c,h),g in q.groupby(KEY[:3]):
            a=g.pivot(index='budget',columns='method',values=metric)
            assert len(a)==14 and a.notna().all().all()
            a['originals']=a[['maxherding','uherding','pc'+str(FIXED[b])]].max(axis=1)
            a['sweep']=a[['maxherding','uherding',*['pc'+str(r) for r in radii(b)]]].max(axis=1)
            for m in RULES:
                for ref in ['originals','sweep','now3','positive','poisson','unit','maxherding','uherding',*RULES]:
                    if m==ref:continue
                    d=(a[m]-a[ref]).round(6)
                    records.append(dict(bank=b,condition=c,half=h,method=m,reference=ref,metric=metric,
                                         wins=(d>0).sum(),ties=(d==0).sum(),n=len(d),mean_pp=d.mean()))
    t.to_csv(HERE/'mass_half_trials.csv',index=False,float_format='%.7f')
    s=pd.DataFrame(records)
    s.to_csv(HERE/'mass_half_summary.csv',index=False,float_format='%.7f')
    print(s.query("metric=='one_nn' and condition=='clean' and method=='dimension'").groupby(
                ['reference']).agg({'wins':'sum','mean_pp':'mean'}).round(3))


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='test':score()
    else:generate(sys.argv[1],int(sys.argv[2]))
