"""Change exactly the target weight in the frozen original PC or MaxHerding trajectory."""
import json
import sys
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,inputs,pilot,Votes,weighted,order,sha,cases,STEPS
from direction import demand
from direction_repeat import changed_graph
from direction_anchor import RADII
from transfer_cpu import orders,ref_frame
import max_weight

WEIGHTS=['unit','scalar','leading','lead']

def gaussian(b,z,v,method,first):
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    engine=max_weight.Continuation(cache)
    ids=np.load(cache/'first.npy')
    np.testing.assert_array_equal(first,ids)
    z=z.astype(np.float64,copy=False)
    fn=Votes(lambda idx:v[idx])
    for _ in range(19):
        if method=='unit':w=np.ones(len(z))
        elif method=='scalar':w=demand(z,ids,'scalar')
        else:w=fn(z,ids,method)
        new,gains=engine.query(np.rint(100000*w)/100000,100)
        assert gains.min()>0
        ids=np.r_[ids,new]
    return ids

def generate(b):
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    r=FIXED[b]
    pc=frozen if r==RADII[b] else changed_graph(b,x,r)
    old=np.load(HERE/f'scale_{b}.npz')[f'plain_{r}']
    np.testing.assert_array_equal(pilot.pick(pc,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000),old)
    k=pc.astype(np.int32)
    archive=np.load(HERE/f'direction_parts_{b}.npz')
    paths={}
    pins=[]
    for family in (['pc','mh'] if b in max_weight.HASHES else ['pc']):
        parent=old if family=='pc' else orders(b,'clean','maxherding')[:2000]
        reference={}
        for c in cases(b):
            for m in WEIGHTS:
                if m in reference:ids=reference[m]
                elif family=='mh':
                    ids=gaussian(b,z,y[c],m,parent[:100])
                elif m=='unit':
                    ids=weighted(k,z,'unit',parent[:100],weight_fn=lambda z,i,m:np.ones(len(z)))
                elif m=='scalar':
                    ids=weighted(k,z,'scalar',parent[:100])
                else:ids=order(k,z,parent[:100],y[c],m)
                if m=='unit':np.testing.assert_array_equal(ids,parent)
                if m=='scalar' and (family=='mh' or r==RADII[b]):
                    np.testing.assert_array_equal(ids,archive[family+'_scalar'])
                if m in ('unit','scalar'):reference[m]=ids
                assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
                np.testing.assert_array_equal(ids[:100],parent[:100])
                paths[family+'_'+c+'_'+m]=ids
                pins.append(dict(bank=b,kernel=family,condition=c,method=m,seed=0,order_digest=sha(ids),
                                 annotation_sha256=ann[c][1]))
                print(b,family,c,m,len(np.setdiff1d(ids[:1400],parent[:1400])),flush=True)
    np.savez_compressed(HERE/f'direct_votes_{b}.npz',**paths)
    pd.DataFrame(pins).to_csv(HERE/f'direct_manifest_{b}.csv',index=False)

def lock():
    import hashlib
    pins=pd.concat([pd.read_csv(HERE/f'direct_manifest_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(pins)==56 and not pins.duplicated(['bank','kernel','method','condition']).any()
    for b in FIXED:
        ids=np.load(HERE/f'direct_votes_{b}.npz')
        for r in pins[pins.bank.eq(b)].itertuples():
            assert sha(ids[r.kernel+'_'+r.condition+'_'+r.method])==r.order_digest
    out=pins.to_csv(index=False).encode()
    dest=HERE/'direct_votes_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(pins),hashlib.sha256(out).hexdigest())

def score(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    ids=np.load(HERE/f'direct_votes_{b}.npz')
    pins=pd.read_csv(HERE/'direct_votes_lock.csv')
    raw=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    pc=raw[raw.method.eq('plain')&raw.radius.eq(FIXED[b])].set_index(['condition','budget'])
    ref=ref_frame(b)
    mh=ref[ref.method.eq('maxherding')].set_index(['condition','budget'])
    rows=[]
    for r in pins[pins.bank.eq(b)].itertuples():
        v=y[r.condition]
        prefix=r.kernel+'_'+r.condition+'_'
        path=ids[prefix+r.method]
        parent=ids[prefix+'unit']
        assert sha(path)==r.order_digest and ann[r.condition][1]==r.annotation_sha256
        sim=test@x[path].T
        for n in STEPS:
            a=path[:n]
            key=pilot.membership(eligible[a],v[a])
            value=100*(v[a[sim[:,:n].argmax(1)]]==truth).mean()
            if n==100 or r.method=='unit':
                check=(pc if r.kernel=='pc' else mh).loc[r.condition,n]
                assert check.membership_key==key and abs(check.one_nn-value)<1e-6 and check.annotation_sha256==r.annotation_sha256
            rows.append(dict(bank=b,condition=r.condition,method=r.method,kernel=r.kernel,budget=n,one_nn=value,
                             membership_key=key,annotation_sha256=r.annotation_sha256,seed=0,
                             changed=len(np.setdiff1d(a,parent[:n]))))
    return rows

def report():
    t=pd.DataFrame([r for b in FIXED for r in score(b)])
    assert len(t)==1120
    t.to_csv(HERE/'direct_trials.csv',index=False,float_format='%.7f')
    a=t.query('budget<=1400 and condition=="clean"').pivot(index=['bank','kernel','budget'],columns='method',values='one_nn')
    print(a.sub(a.unit,axis=0).groupby(level=[0,1]).mean().round(3).to_string())
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b=='report':report()
        else:generate(b)
