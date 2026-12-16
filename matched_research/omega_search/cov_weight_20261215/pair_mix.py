"""Fit one graph fraction on observed label pairs, keeping both kinds of support fixed."""
import hashlib
import sys
import numpy as np
import pandas as pd

from evidence import HERE, BANKS, inputs, make_kernel, pilot, centered, cases, sha
from supported_votes import select

RULES=['pair_corr','pair_gap']
PARENT='instantf'


def estimate(q,r,h,rule):
    """Centered covariance on unordered pairs, endpoints allowed."""
    assert rule in RULES
    if len(h)==0 or np.max(h)==np.min(h):
        return .5
    a=np.stack((q,r),axis=0).astype(float,copy=False)
    a-=a.mean(axis=1,keepdims=True)
    d=a@(h-h.mean())
    if d.max()<=0:
        return .5
    if rule=='pair_gap':
        d=np.maximum(d,0.)
        return d[0]/d.sum()
    v=a@a.T
    if np.linalg.det(v)<=1.e-12*(np.trace(v)**2):
        return .5
    beta=np.linalg.solve(v,d)
    if beta.min()>0:
        return beta[0]/beta.sum()
    return float(np.argmax(d/np.sqrt(v.diagonal()))==0)


def parent(b):
    a=np.load(HERE/f'vote_online_{b}.npz')['ids']
    p=pd.read_csv(HERE/'vote_online_lock.csv').set_index('bank')
    assert p.loc[b,'order_digest']==sha(a)
    return a


class Mix:
    def __init__(self, x, ask, rule, limit):
        self.x,self.ask,self.rule=x,ask,rule
        self.a=.5
        self.records=[]
        self.ids=[]
        self.obs=np.empty(0,np.int64)
        self.mq=np.zeros(len(x))
        self.mr=np.zeros(len(x))
        self.qp=np.empty((limit*(limit-1))//2)
        self.rp=np.empty_like(self.qp)

    def increment(self,i,graph):
        raw=np.square((self.x@self.x[i]).astype(float))
        n=len(self.ids)
        start=(n*(n-1))//2
        self.qp[start:start+n]=graph[self.ids]
        self.rp[start:start+n]=raw[self.ids]
        self.ids.append(i)
        self.mq+=graph
        self.mr+=raw
        return self.a*graph+(1-self.a)*raw

    def signal(self,z,ids,unused):
        if self.rule==PARENT:
            return np.ones(len(z))
        np.testing.assert_array_equal(ids,self.ids)
        self.obs=np.r_[self.obs,self.ask(ids[len(self.obs):])]
        i,j=np.tril_indices(len(ids),k=-1)
        h=(self.obs[i]==self.obs[j]).astype(float)
        self.a=estimate(self.qp[:len(h)],self.rp[:len(h)],h,self.rule)
        self.records.append((len(ids),self.a,int(h.sum())))
        return np.ones(len(z))

    def rebuild(self,z,ids):
        return self.a*self.mq+(1-self.a)*self.mr


def generate(b,c):
    assert b in BANKS and c in cases(b)
    x,_,_,e,y,ball,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,ball,near,z)
    f=centered(x)
    ref=parent(b)
    rows=[]
    for rule in ([PARENT] if c=='clean' else [])+RULES:
        mix=Mix(f,lambda ids:y[c][ids],rule,2000)
        ids=select(k,z,'live_product',mix.signal,overlap=None if rule==PARENT else mix,increment=mix.increment)
        if rule==PARENT:
            np.testing.assert_array_equal(ref,ids)
            print('Replayed all 2,000',b,flush=True)
            continue
        np.testing.assert_array_equal(ref[:100],ids[:100])
        np.testing.assert_array_equal(mix.obs,y[c][ids[:-100]])
        assert len(np.unique(ids))==2000 and len(mix.records)==19
        rows.extend(dict(bank=b,condition=c,method=rule,seed=0,annotation_sha256=ann[c][1],
                    budget=n,graph_fraction=a,same_pairs=h,order_digest=sha(ids),
                    membership_key=pilot.membership(e[ids[:n]],mix.obs[:n])) for n,a,h in mix.records)
        np.savez_compressed(HERE/f'pair_mix_{b}_{c}_{rule}.npz',ids=ids)
        print(b,c,rule,'changed',len(np.setdiff1d(ids[:1400],ref[:1400])),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'pair_mix_coefs_{b}_{c}.csv',index=False,float_format='%.12f')


def lock():
    t=pd.concat([pd.read_csv(HERE/f'pair_mix_coefs_{b}_{c}.csv') for b in BANKS for c in cases(b)])
    assert len(t)==190 and t.graph_fraction.between(0,1).all() and t.seed.eq(0).all()
    for (b,c,m),p in t.groupby(['bank','condition','method']):
        ids=np.load(HERE/f'pair_mix_{b}_{c}_{m}.npz')['ids']
        assert len(ids)==len(np.unique(ids))==2000 and p.order_digest.eq(sha(ids)).all()
        assert p.budget.tolist()==list(range(100,2000,100))
        assert p.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        np.testing.assert_array_equal(ids[:100],parent(b)[:100])
    buf=t.to_csv(index=False,float_format='%.12f').encode()
    path=HERE/'pair_mix_lock.csv'
    if path.exists():assert path.read_bytes()==buf
    else:path.write_bytes(buf)
    print(hashlib.sha256(buf).hexdigest())


def history(b,c,m):
    if m==PARENT:return parent(b)
    import resolved
    return resolved.history(b,c,m,'pair_mix')


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(*sys.argv[1:])
