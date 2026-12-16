"""Repeat the fixed first-batch safeguard for all original synthetic annotations."""
import sys
import numpy as np
import pandas as pd
from pending_votes import HERE,FIXED,inputs,make_kernel,acquire,sha,loo,cases
from class_votes import pilot,STEPS
from noise_report import KEY,controls

def generate(b):
    x,_,_,_,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=None
    original=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    ids=np.load(HERE/f'pending_{b}.npz')
    first=original[:100]
    paths={}
    rows=[]
    for c,v in y.items():
        votes=int(loo(z,first,v[first]).sum())
        if votes<=50:path=original
        elif c in cases(b):path=ids[c+'_pending']
        else:
            if k is None:k=make_kernel(b,x,frozen,near,z)
            path=acquire(k,z,lambda ix:v[ix])
        np.testing.assert_array_equal(path[:100],first)
        if c in cases(b):np.testing.assert_array_equal(path,ids[c+'_guard'])
        assert len(np.unique(path))==2000 and path.min()>=0 and path.max()<len(x)
        paths[c]=path
        rows.append(dict(bank=b,condition=c,correct=votes,order_digest=sha(path),
                         annotation_sha256=ann[c][1],seed=0))
        print(b,c,votes,flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'pending_noise_manifest_{b}.csv',index=False)
    np.savez_compressed(HERE/f'pending_noise_{b}.npz',**paths)

def lock():
    import hashlib
    p=pd.concat([pd.read_csv(HERE/f'pending_noise_manifest_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(p)==49 and not p.duplicated(KEY[:2]).any()
    for b in FIXED:
        ids=np.load(HERE/f'pending_noise_{b}.npz')
        for r in p[p.bank.eq(b)].itertuples():assert sha(ids[r.condition])==r.order_digest
    contents=p.to_csv(index=False).encode()
    d=HERE/'pending_noise_lock.csv'
    if d.exists():assert d.read_bytes()==contents
    else:d.write_bytes(contents)
    print(p.query('correct>50')[['bank','condition','correct']])
    print('Locked',len(p),hashlib.sha256(contents).hexdigest())

def report():
    raw=pd.read_csv(HERE/'immediate_raw.csv').query('geometry=="now3" and method=="scalar"').set_index(KEY)
    obs=pd.read_csv(HERE/'pending_trials.csv').query('method=="guard"')
    pins=pd.read_csv(HERE/'pending_noise_lock.csv')
    results=[]
    for b in FIXED:
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        ids=np.load(HERE/f'pending_noise_{b}.npz')
        old=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        for r in pins[pins.bank.eq(b)].itertuples():
            v=y[r.condition]
            a=ids[r.condition]
            assert sha(a)==r.order_digest and r.annotation_sha256==ann[r.condition][1]
            if r.correct<=50:np.testing.assert_array_equal(a,old)
            sim=test@x[a].T if r.correct>50 else None
            for n in STEPS:
                parent=raw.loc[b,r.condition,n]
                assert parent.annotation_sha256==r.annotation_sha256
                membership=pilot.membership(eligible[a[:n]],v[a[:n]])
                if sim is None:
                    assert parent.membership_key==membership
                    value=parent.one_nn
                else:value=100*np.mean(v[a[sim[:,:n].argmax(1)]]==truth)
                results.append(dict(bank=b,condition=r.condition,budget=n,seed=0,correct=r.correct,
                    one_nn=value,membership_key=membership,annotation_sha256=r.annotation_sha256,
                    changed=len(np.setdiff1d(a[:n],old[:n]))))
        print(b,flush=True)
    t=pd.DataFrame(results)
    check=obs.merge(t,on=KEY+['annotation_sha256','seed','membership_key','correct','changed'],validate='one_to_one')
    assert len(t)==980 and len(check)==180
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    t.to_csv(HERE/'pending_extension.csv',index=False,float_format='%.7f')
    a=controls()
    a['originals']=a[['best3','published']].max(axis=1)
    q=t[t.budget.le(1400)].merge(a[KEY+['originals']],on=KEY,validate='one_to_one')
    d=(q.one_nn-q.originals).round(6)
    print(d.groupby(q.condition.str.replace(r'\d+$','',regex=True)).agg(['mean',lambda v:v.gt(0).sum(),'size']))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b=='report':report()
        else:generate(b)
