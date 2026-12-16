"""Gate the previous target discount by the match to its current raw nearest representative."""
import sys
import hashlib
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,inputs,make_kernel,weighted,sha,pilot,validation,STEPS,cases
from direction import mass

RULES=['match','smoothed','mismatch']
PARENTS=['unit','scalar']

class OwnerWeight:
    def __init__(self,x):
        self.x=x
        self.owner=np.full(len(x),-1,dtype=int)
        self.best=np.full(len(x),-np.inf)
        self.count=0
    def __call__(self,z,ids,rule):
        new=ids[self.count:]
        assert len(new)>0
        sim=self.x@self.x[new].T
        i=sim.argmax(axis=1)
        best=sim[np.arange(len(z)),i]
        replace=best>self.best
        self.best[replace]=best[replace]
        self.owner[replace]=new[i[replace]]
        self.count=len(ids)
        assert (self.owner>=0).all()
        q=np.clip(np.einsum('ij,ij->i',z,z[self.owner]),0,1)**2
        if rule=='mismatch':return 1-q
        m=mass(z,ids)
        if rule=='match':return 1/(1+q*m)
        if rule=='smoothed':return 1-q*m/(1+m)
        raise ValueError(rule)

def generate(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    previous=np.load(HERE/f'mix_orders_{b}.npz')
    seq={name:previous['average3_'+m] for name,m in zip(PARENTS,['directed','scalar'])}
    pins=[]
    for rule in RULES:
        seq[rule]=weighted(k,z,rule,seq['unit'][:100],weight_fn=OwnerWeight(x))
        print(b,rule,len(np.setdiff1d(seq[rule][:1400],seq['scalar'][:1400])),flush=True)
    for name,ids in seq.items():
        assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
        np.testing.assert_array_equal(ids[:100],seq['unit'][:100])
        pins.append(dict(bank=b,method=name,order_digest=sha(ids)))
    np.savez_compressed(HERE/f'match_orders_{b}.npz',**seq)
    pd.DataFrame(pins).to_csv(HERE/f'match_manifest_{b}.csv',index=False)

def lock():
    p=pd.concat([pd.read_csv(HERE/f'match_manifest_{b}.csv') for b in FIXED])
    assert len(p)==25 and not p.duplicated(['bank','method']).any()
    for b in FIXED:
        orders=np.load(HERE/f'match_orders_{b}.npz')
        for r in p[p.bank.eq(b)].itertuples():assert sha(orders[r.method])==r.order_digest
    out=p.to_csv(index=False).encode()
    path=HERE/'match_lock.csv'
    if path.exists():assert path.read_bytes()==out
    else:path.write_bytes(out)
    print('match',len(p),hashlib.sha256(out).hexdigest(),flush=True)

def measure(b,valid=False):
    x,test,truth,eligible,y,_,_,_,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    if valid:test,truth=validation(b,eligible)
    parents=pd.read_csv(HERE/f'mix_scores_{b}.csv').query('geometry=="average3"').set_index(['condition','budget','method'])
    p=pd.read_csv(HERE/'match_lock.csv')
    seq=np.load(HERE/f'match_orders_{b}.npz')
    rows=[]
    for row in p[p.bank.eq(b)].itertuples():
        m=row.method
        ids=seq[m]
        assert sha(ids)==row.order_digest
        sim=test@x[ids].T
        owners={n:ids[sim[:,:n].argmax(1)] for n in STEPS if not valid or n<=1400}
        for c in (cases(b) if valid else y):
            v=y[c]
            sums=np.zeros((z.shape[1],x.shape[1]),np.float32)
            for n in STEPS:
                if n>1400 and valid:break
                a=ids[:n]
                owner=owners[n]
                key=pilot.membership(eligible[a],v[a])
                score=100*np.mean(v[owner]==truth)
                r=dict(bank=b,condition=c,budget=n,method=m,seed=0,membership_key=key,annotation_sha256=ann[c][1],
                       one_nn=score,changed=len(np.setdiff1d(a,seq['scalar'][:n])))
                if valid:
                    np.add.at(sums,v[a[-100:]],x[a[-100:]])
                    pred=test@pilot.unit(sums).T
                    pred[:,np.linalg.norm(sums,axis=1)==0]=-np.inf
                    r['prototype']=100*(pred.argmax(1)==truth).mean()
                elif m in PARENTS or n==100:
                    base=parents.loc[c,n,'directed' if m=='unit' else 'scalar']
                    assert base.membership_key==key and base.annotation_sha256==ann[c][1] and abs(base.one_nn-score)<1e-6
                rows.append(r)
    print(b,len(rows),'measured',flush=True)
    return rows

def report(valid):
    t=pd.DataFrame([r for b in FIXED for r in measure(b,valid)])
    assert len(t)==(630 if valid else 4900)
    t.to_csv(HERE/('match_validation.csv' if valid else 'match_trials.csv'),index=False,float_format='%.7f')
    a=t[t.condition.eq('clean')&t.budget.le(1400)]
    for m in (['one_nn','prototype'] if valid else ['one_nn']):
        z=a.pivot(index=['bank','budget'],columns='method',values=m)
        print(m,z.sub(z.scalar,axis=0).groupby(level=0).mean().round(3).to_string())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b in ('valid','test'):report(b=='valid')
        else:generate(b)
