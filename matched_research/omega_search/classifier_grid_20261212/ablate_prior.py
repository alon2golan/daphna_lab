"""Change one part of the class geometry on a single, frozen MaxHerding sequence."""
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from core import HERE, CACHE, LIB, frozen, labeled, membership, validated, metadata
from combine import save

OUTPUT=HERE/'prior'
OUTPUT.mkdir(exist_ok=True)
EXTRA=['centered','global_full','local_full','uncentered','mutual_uncentered']


def scatter_variants(z,n,ops):
    yield 'global_full',z,True,.5
    r=ops['local_residuals'](z,n)
    yield 'local_full',r,True,.5
    yield 'uncentered',r,False,.25
    # Chen, Shi and Huang, eqs. 3 and 5. Only transfer their scatter into our head.
    # Use reciprocal edges. Points lacking reciprocal neighbors contribute no residual.
    rows=np.repeat(np.arange(len(z)),n.shape[1])
    A=csr_matrix((np.ones(len(rows),np.float32),(rows,n.ravel())),shape=(len(z),len(z)))
    A=A.minimum(A.T).tocsr()
    degree=A.getnnz(axis=1)
    ok=degree>0
    r=z[ok]-(A[ok]@z)/degree[ok,None].astype(np.float32)
    yield 'mutual_uncentered',r,False,.25


def transform(z,x,mu,r,center,exponent,unit):
    u=r.astype(np.float64)
    if center:
        u-=u.mean(axis=0)
    C=u.T@u/len(u)
    del u
    e,V=np.linalg.eigh(C)
    Q=(V*np.maximum(e,e.mean()*1e-6)**(-exponent))@V.T
    mapped=(z-mu)@Q
    scale=np.sqrt(np.sum((z-mu)**2)/np.sum(mapped**2))
    return [unit((a*scale+mu).astype(np.float32)-mu).astype(np.float32)
            for a in [mapped,(x-mu)@Q]]


def run(bank):
    ops=frozen()
    raw,_,_,eligible,obs,test,truth=validated(bank)
    nn=np.load(CACHE/f'{bank}_exact13.npy')
    proof=json.loads((LIB/'prototype_maxherding_20261211'/bank/'audit.json').read_text())
    assert nn.shape==(len(raw),13)
    assert hashlib.sha256(nn.astype('<i4').tobytes()).hexdigest()==proof['neighbor_hash']
    unit=ops['unit']
    z=unit(raw)
    x=unit(test)
    mu=z.mean(0,dtype=np.float64)
    ids=labeled(bank,'maxherding','clean',eligible,obs['clean'])[:1400]
    data=pd.read_csv(HERE/f'main/{bank}/accuracy.csv').query("budget<=1400 and method=='maxherding'").copy()
    pins=metadata(bank)['annotations']
    checks=[]
    for r in data.itertuples():
        b=r.budget
        labs=obs[r.condition][ids[:b]]
        assert r.membership_key==membership(eligible[ids[:b]],labs)
        assert r.annotation_sha256==pins[r.condition][1] and r.test_count==len(truth)
        checks.append((ids[:b],labs))
    def evaluate(a,b):
        return [100*np.mean(ops['predict'](a,b,i,y)==truth) for i,y in checks]
    data['centered']=evaluate(unit(z-mu).astype(np.float32),unit(x-mu).astype(np.float32))
    old=pd.read_csv(LIB/f'prototype_readout_controls_20261211/{bank}/accuracy.csv').query("method=='centered_angular'")
    ref=old.merge(data,on=['bank','condition','seed','membership_key','annotation_sha256','test_count','budget'],validate='one_to_one')
    assert len(ref)==len(old)>0
    np.testing.assert_allclose(ref.centered,ref.accuracy,atol=1e-5,rtol=0)
    for name,r,center,exponent in scatter_variants(z,nn,ops):
        data[name]=evaluate(*transform(z,x,mu,r,center,exponent,unit))
        if name=='mutual_uncentered':
            data['no_mutual_neighbor']=len(z)-len(r)
        print(bank,name,'finished',len(data),flush=True)
    save(data,OUTPUT/f'{bank}.csv')


def report():
    data=pd.concat([pd.read_csv(OUTPUT/f'{bank}.csv') for bank in ['byol','simclr','imagenet50']],ignore_index=True)
    assert len(data)==406 and data[EXTRA].notna().all().all()
    data['regime']=data.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    rows=[]
    for (bank,regime),sub in data.groupby(['bank','regime']):
        for first,other in [('local','global'),('local','centered'),('global','centered'),
                            ('local','local_full'),('global','global_full'),('local','uncentered'),
                            ('uncentered','mutual_uncentered'),('local','mutual_uncentered')]:
            d=(sub[first]-sub[other]).round(6)
            rows.append(dict(bank=bank,regime=regime,head=first,reference=other,n=len(d),wins=d.gt(0).sum(),
                             ties=d.eq(0).sum(),mean_pp=d.mean(),mean_abs_pp=d.abs().mean()))
    out=pd.DataFrame(rows)
    save(out,OUTPUT/'contrasts.csv')
    print(out.query("regime=='sym' and head=='local'").round(4).to_string(index=False))


if __name__=='__main__':
    for bank in ('byol','simclr','imagenet50'):
        run(bank)
    report()
