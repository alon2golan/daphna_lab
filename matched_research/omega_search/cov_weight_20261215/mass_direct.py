"""Apply only the support weight to ordinary ProbCover and full-pool MaxHerding."""
import sys
import hashlib
import numpy as np
import pandas as pd
from cover_chance import cover,gaussian,geometry
from mass_balance import HERE,KEY,product,inputs,BANKS,pilot,sha,stats,comparisons
from mass_shrink import multiplier

KERNELS=['pc','mh']
RULES=['unit','now3','dimension']


class Count:
    def __init__(self,z,method):
        assert method in RULES
        self.z=np.ascontiguousarray(z,dtype=float)
        e=product(self.z,np.ones(len(z)))*self.z.shape[1]/len(z)
        self.f={'unit':np.zeros(len(z)),'now3':np.ones(len(z)),
                'dimension':multiplier(e,'dimension')}[method]
        self.support=np.zeros(len(z))
        self.weights=np.full(len(z),100000,dtype=np.int64)

    def update(self,i):
        if self.f[i]==0:return self.weights
        self.support+=self.f[i]*np.square(self.z@self.z[i])
        new=np.rint(100000/(1+self.support)).astype(np.int64)
        assert (new<=self.weights).all() and new.min()>0
        self.weights=new
        return new


def generate(b):
    x,_,_,_,y,frozen,_,_,z,_=inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    g,_,base=geometry(b,x,frozen)
    k=g.astype(np.int32)
    orig=np.load(HERE/f'ball_repair_{b}.npz')
    np.testing.assert_array_equal(base,orig['pc_unit'])
    paths={}
    for family in KERNELS:
        parent=orig[family+'_unit']
        for m in RULES:
            counter=Count(z,m)
            if family=='pc':a=cover(k,z,m,base[:100],count=counter)
            else:a=gaussian(b,z,m,parent[:100],count=counter)
            assert len(a)==len(np.unique(a))==2000
            np.testing.assert_array_equal(a[:100],parent[:100])
            if m=='unit':np.testing.assert_array_equal(a,parent)
            paths[family+'_'+m]=a
            print(b,family,m,len(np.setdiff1d(a[:1400],parent[:1400])),flush=True)
    np.savez_compressed(HERE/f'mass_direct_{b}.npz',**paths)


def lock():
    records=[]
    for b in BANKS:
        orders=np.load(HERE/f'mass_direct_{b}.npz')
        for k in KERNELS:
            for m in RULES:
                a=orders[k+'_'+m]
                records.append(dict(bank=b,kernel=k,method=m,order_digest=sha(a)))
    blob=pd.DataFrame(records).to_csv(index=False).encode()
    path=HERE/'mass_direct_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def evaluate(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    orders=np.load(HERE/f'mass_direct_{b}.npz')
    pins=pd.read_csv(HERE/'mass_direct_lock.csv').set_index(['bank','kernel','method'])
    rows=[]
    for k in KERNELS:
        ref=orders[k+'_unit']
        for m in RULES:
            a=orders[k+'_'+m]
            assert sha(a)==pins.loc[(b,k,m),'order_digest']
            sim=test@x[a].T
            for n in range(100,2001,100):
                ids=a[:n]
                near=ids[sim[:,:n].argmax(1)]
                changes=len(np.setdiff1d(ids,ref[:n]))
                for c,v in y.items():
                    rows.append(dict(bank=b,condition=c,kernel=k,method=m,budget=n,seed=0,
                           annotation_sha256=ann[c][1],membership_key=pilot.membership(e[ids],v[ids]),
                           one_nn=100*np.mean(v[near]==truth),changed=changes))
    return rows


def test():
    t=pd.DataFrame([row for b in BANKS for row in evaluate(b)])
    assert len(t)==3480 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all()
    assert t[t.budget.eq(100)].groupby(KEY+['kernel']).membership_key.nunique().eq(1).all()
    old=pd.read_csv(HERE/'ball_repair_trials.csv')
    controls=old.query("method=='unit'")
    p=t.merge(controls,on=KEY+['kernel','method','seed','membership_key','annotation_sha256'],validate='one_to_one')
    assert len(p)==1160
    np.testing.assert_allclose(p.one_nn_x,p.one_nn_y,atol=1.e-6)
    base=comparisons()
    names=['originals','maxherding','uherding','published','fine_pc','with_npc','extended','budget_oracle']
    rows=[]
    for k in KERNELS:
        q=t[t.kernel.eq(k)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        q=q.merge(base[KEY+names],on=KEY,validate='one_to_one')
        assert len(q)==580
        np.testing.assert_allclose(q.unit,q.maxherding if k=='mh' else q.fine_pc,atol=1.e-6)
        family=stats(q,'1NN',RULES[1:],['unit','now3',*names],[1400,2000])
        rows.extend(dict(r,kernel=k) for r in family)
    s=pd.DataFrame(rows)
    t.to_csv(HERE/'mass_direct_trials.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'mass_direct_summary.csv',index=False,float_format='%.7f')
    print(s.query('condition=="clean" and limit==1400 and method=="dimension"').pivot(
        index=['bank','kernel'],columns='reference',values=['wins','mean_pp']).loc[:,(
        ['wins','mean_pp'],['unit','originals','now3'])].round(3).to_string())


if __name__=='__main__':
    task=sys.argv[1]
    if task=='lock':lock()
    elif task=='test':test()
    else:generate(task)
