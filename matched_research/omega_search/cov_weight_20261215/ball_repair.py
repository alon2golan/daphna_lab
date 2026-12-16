"""Can a representative in a ProbCover ball compensate for a poorly matched 1NN?"""
import hashlib
import sys

import numpy as np
import pandas as pd

from evidence_direct import gaussian
from evidence import HERE,FIXED,inputs,sha,pilot,weighted,BANKS
from noise_transfer import geometry
from coherence import agree

RULES=['miss','quality','repair']
PARENTS=['mh','pc']


def quality(g,z):
    """Uniform over the fixed ball, including the center."""
    u=agree(g,z)
    u.data=np.clip(u.data.astype('d'),0,1)**2
    return np.asarray(u.sum(axis=1)).ravel()/np.diff(g.indptr)


class Repair:
    def __init__(self,x,q):
        self.x=x
        self.q=q
        self.nearest=np.zeros(len(x),int)
        self.best=np.full(len(x),-np.inf)
        self.ids=np.empty(0,int)

    def __call__(self,z,ids,method):
        if method=='quality':return self.q
        if method not in ['miss','repair']:raise ValueError(method)
        np.testing.assert_array_equal(ids[:len(self.ids)],self.ids)
        add=ids[len(self.ids):]
        assert len(add)>0
        s=self.x@self.x[add].T
        k=s.argmax(axis=1)
        score=s[np.arange(len(k)),k]
        self.nearest=np.where(score>self.best,add[k],self.nearest)
        self.best=np.maximum(self.best,score)
        self.ids=ids.copy()
        match=np.einsum('ij,ij->i',z,z[self.nearest])
        miss=1.-np.clip(match,0,1)**2
        return miss if method=='miss' else miss*self.q


def select(b):
    x,_,_,_,y,frozen,_,_,z,ann=inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    g,_,base=geometry(b,x,frozen)
    k=g.astype(np.int32)
    z=np.asarray(z,dtype=np.float64)
    q=quality(g,z)
    assert np.all((q>0)&(q<=1))
    orig=np.load(HERE/f'direct_votes_{b}.npz')
    np.testing.assert_array_equal(base,orig['pc_clean_unit'])
    a={}
    rows=[]
    for family in PARENTS:
        parent=orig[family+'_clean_unit']
        for rule in ['unit',*RULES]:
            name=family+'_'+rule
            w=Repair(x,q) if rule!='unit' else None
            if family=='mh':ids=gaussian(b,z,parent,w,rule)
            else:ids=weighted(k,z,rule,parent[:100],weight_fn=w or (lambda *_:np.ones(len(z))))
            if rule=='unit':np.testing.assert_array_equal(ids,parent)
            np.testing.assert_array_equal(ids[:100],parent[:100])
            assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
            rows.append(dict(bank=b,kernel=family,method=rule,seed=0,radius=FIXED[b]/1000,
                             order_digest=sha(ids),feature_sha256=pilot.metadata(b)['feature_sha256']))
            a[name]=ids
            print(b,name,len(np.setdiff1d(ids[:1400],parent[:1400])),flush=True)
    np.savez_compressed(HERE/f'ball_repair_{b}.npz',**a)
    pd.DataFrame(rows).to_csv(HERE/f'ball_repair_{b}.csv',index=False)


def lock():
    t=pd.concat([pd.read_csv(HERE/f'ball_repair_{b}.csv') for b in BANKS])
    assert len(t)==24 and not t.duplicated(['bank','kernel','method']).any()
    for b in BANKS:
        a=np.load(HERE/f'ball_repair_{b}.npz')
        for r in t[t.bank.eq(b)].itertuples():
            assert sha(a[r.kernel+'_'+r.method])==r.order_digest and r.radius==FIXED[b]/1000
    blob=t.to_csv(index=False).encode()
    out=HERE/'ball_repair_lock.csv'
    if out.exists():assert out.read_bytes()==blob
    else:out.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:select(sys.argv[1])
