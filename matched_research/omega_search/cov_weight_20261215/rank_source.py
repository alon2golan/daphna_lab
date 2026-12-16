"""Change only how the class of a target is predicted for Class rank."""
import hashlib
import sys
import numpy as np
import pandas as pd
import class_rank
import resolved
from consensus import HERE, BANKS, inputs, make_kernel, pilot, cases, sha, select
from evidence import centered

RULES=['nearest_label','mean_label']
PARENT='rank_only'


class Query:
    def __init__(self,rule,x,f,ask):
        self.rule=rule
        self.x,self.f,self.ask=x,f,ask
        self.seen=np.empty(0,np.int64)
        self.known=np.empty(0,np.int64)
        self.best=np.full(len(x),-np.inf)
        self.nearest=np.zeros(len(x),int)
        self.rows=[]

    def __call__(self,z,ids,unused):
        n=len(self.seen)
        np.testing.assert_array_equal(self.seen,ids[:n])
        new=ids[n:]
        self.known=np.r_[self.known,self.ask(new)]
        self.seen=ids.copy()
        if self.rule=='nearest_label':
            sim=self.x@self.x[new].T
            arg=sim.argmax(axis=1)
            score=sim[np.arange(len(self.x)),arg]
            self.nearest=np.where(score>self.best,n+arg,self.nearest)
            self.best=np.maximum(self.best,score)
            leader=self.known[self.nearest]
        elif self.rule=='mean_label':
            classes,which=np.unique(self.known,return_inverse=True)
            sums=np.zeros((len(classes),self.f.shape[1]),float)
            np.add.at(sums,which,self.f[ids])
            leader=classes[(self.f@pilot.unit(sums).T).argmax(axis=1)]
        else:raise ValueError(self.rule)
        rank=class_rank.ranks(self.f,ids,self.known,leader)
        self.rows.append((len(ids),rank.mean(),np.mean(rank==1)))
        return rank


def generate(b):
    x,_,_,e,y,ball,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,ball,near,z)
    f=pilot.unit(centered(x).astype(float))
    rows=[]
    for c in cases(b):
        ref=class_rank.history(b,c,PARENT)
        for m in RULES:
            query=Query(m,x,f,lambda ix:y[c][ix])
            a=select(k,z,'live_product',query)
            assert len(a)==len(np.unique(a))==2000
            np.testing.assert_array_equal(a[:100],ref[:100])
            np.testing.assert_array_equal(query.known,y[c][a[:-100]])
            np.savez_compressed(HERE/f'rank_source_{b}_{c}_{m}.npz',ids=a)
            rows.extend(dict(bank=b,condition=c,budget=n,seed=0,method=m,
                order_digest=sha(a),annotation_sha256=ann[c][1],
                membership_key=pilot.membership(e[a[:n]],query.known[:n]),mean_rank=r,full_weight=p)
                for n,r,p in query.rows)
            print(b,c,m,len(np.setdiff1d(a[:1400],ref[:1400])),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'rank_source_checks_{b}.csv',index=False,float_format='%.10f')


def lock():
    t=pd.concat([pd.read_csv(HERE/f'rank_source_checks_{b}.csv') for b in BANKS])
    assert len(t)==190 and t.seed.eq(0).all() and t.mean_rank.between(0,1).all()
    for (b,c,m),g in t.groupby(['bank','condition','method']):
        a=np.load(HERE/f'rank_source_{b}_{c}_{m}.npz')['ids']
        assert g.order_digest.eq(sha(a)).all() and len(a)==len(np.unique(a))==2000
        assert g.budget.tolist()==list(range(100,2000,100))
        assert g.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        np.testing.assert_array_equal(a[:100],class_rank.history(b,c,PARENT)[:100])
    data=t.to_csv(index=False,float_format='%.10f').encode()
    pin=HERE/'rank_source_lock.csv'
    if pin.exists():assert pin.read_bytes()==data
    else:pin.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


def history(b,c,m):
    if m==PARENT:return class_rank.history(b,c,m)
    return resolved.history(b,c,m,'rank_source')


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(sys.argv[1])
