"""Screen only the locked orders on the earlier validation images."""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from evidence import HERE,BANKS,RULES,PARENTS,cases,inputs,centered,pilot,sha,validation
from noise_report import KEY

def check(b,phase='pilot',rules=RULES):
    x,_,_,eligible,y,_,_,_,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    val,goal=validation(b,eligible)
    xc=centered(x)
    test=pilot.unit(val-x.mean(axis=0,dtype=np.float64).astype('f'))
    paths=np.load(HERE/f'evidence_{phase}_{b}.npz')
    base=np.load(HERE/f'cv_pilot_{b}.npz')
    pins=pd.read_csv(HERE/f'evidence_{phase}_lock.csv')
    prev=pd.read_csv(HERE/'cv_pilot_lock.csv')
    lookup=pd.concat([pins,prev]).set_index(['bank','condition','method'])
    assert lookup.index.is_unique
    records=[]
    for c in cases(b):
        for m in [*PARENTS,*rules]:
            r=lookup.loc[b,c,m]
            ids=(base if m in PARENTS else paths)[c+'_'+m]
            assert sha(ids)==r.order_digest and ann[c][1]==r.annotation_sha256
            v=y[c]
            sim=val@x[ids[:1400]].T
            sums=np.zeros((z.shape[1],x.shape[1]),np.float32)
            gram=xc[ids[:1400]].astype(float)
            gram=gram@gram.T
            gram.flat[::1401]+=1
            labels=np.eye(z.shape[1])[v[ids[:1400]]]
            for n in range(100,1401,100):
                add=ids[n-100:n]
                np.add.at(sums,v[add],x[add])
                means=pilot.unit(sums)
                pred=val@means.T
                pred[:,np.linalg.norm(means,axis=1)==0]=-np.inf
                owner=ids[sim[:,:n].argmax(1)]
                a=cho_solve(cho_factor(gram[:n,:n],check_finite=False),labels[:n],check_finite=False)
                fitted=xc[ids[:n]].T@a.astype('f')
                cls=(test@fitted).argmax(1)
                records.append(dict(bank=b,condition=c,method=m,budget=n,seed=0,
                         annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[ids[:n]],v[ids[:n]]),
                         one_nn=100*(v[owner]==goal).mean(),linear=100*(cls==goal).mean(),
                         prototype=100*(pred.argmax(1)==goal).mean()))
            print(b,c,m,'verified',flush=True)
    t=pd.DataFrame(records)
    old=pd.read_csv(HERE/'cv_validation.csv')
    common=t.merge(old,on=KEY+['method'],validate='one_to_one')
    assert len(common)==len(cases(b))*14*len(PARENTS)
    for j in ('one_nn','prototype'):np.testing.assert_allclose(common[j+'_x'],common[j+'_y'],atol=1e-6)
    t.to_csv(HERE/f'evidence_{phase}_valid_{b}.csv',index=False,float_format='%.7f')

def rank(t,rules=RULES):
    clean=t[t.condition.eq('clean')].copy()
    clean['joint']=(clean.one_nn+clean.linear)/2
    for k in ('one_nn','linear','prototype','joint'):
        v=clean.pivot(index=KEY,columns='method',values=k)
        assert v.notna().all().all()
        diff=v.sub(v.scalar,axis=0)[rules].groupby(level=0).mean()
        print(k+' vs scalar')
        print(diff.round(3).to_string())
    return [diff.min(axis=0).idxmax(),diff.loc['imagenet50'].idxmax()]

def report():
    t=pd.concat([pd.read_csv(HERE/f'evidence_pilot_valid_{b}.csv') for b in BANKS])
    assert len(t)==560 and not t.duplicated(KEY+['method']).any()
    print('Shortlist',list(dict.fromkeys(rank(t))))
def combine():
    a,b=[pd.concat([pd.read_csv(HERE/f'evidence_{phase}_valid_{bank}.csv') for bank in BANKS]) for phase in ['pilot','blend']]
    check=a.merge(b,on=KEY+['method','annotation_sha256','seed','membership_key'],validate='one_to_one')
    assert len(check)==280
    for m in ['one_nn','prototype','linear']:
        np.testing.assert_allclose(check[m+'_x'],check[m+'_y'],atol=1e-6)
    t=pd.concat([a,b[~b.method.isin(PARENTS)]],ignore_index=True)
    assert len(t)==770 and not t.duplicated(KEY+['method']).any()
    t.to_csv(HERE/'evidence_validation.csv',index=False,float_format='%.7f')
    print('Validation membership and scores matched for all',len(t),'rows.')

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        elif b=='combine':combine()
        else:check(b)
