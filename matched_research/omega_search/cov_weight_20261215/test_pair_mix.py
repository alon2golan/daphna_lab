"""Verify the coefficient, the signal's information boundary, and all greedy steps."""
import numpy as np
from scipy.sparse import csr_matrix
from pair_mix import Mix, RULES, PARENT, estimate, select


def check_math():
    rng=np.random.default_rng(422)
    for _ in range(120):
        q,r=rng.random((2,500))
        b=rng.uniform(-.5,1.5)
        h=(b*q+(1-b)*r+rng.normal(0,.2,len(q))>.5).astype(float)
        for method in RULES:
            a=estimate(q,r,h,method)
            assert 0<=a<=1
            # Affine changes to conditional agreement cancel in the covariance ratio.
            np.testing.assert_allclose(a,estimate(q,r,.65*h+.1,method),atol=1.e-10)
            if method=='pair_corr':
                t=np.arange(1001)[:,None]/1000
                v=t*q+(1-t)*r
                v-=v.mean(axis=1,keepdims=True)
                best=np.max((v@(h-h.mean()))/np.linalg.norm(v,axis=1))
                w=a*q+(1-a)*r
                actual=(w@(h-h.mean()))/np.linalg.norm(w-w.mean())
                assert actual+1.e-9>=best
            else:
                gaps=np.maximum([x[h==1].mean()-x[h==0].mean() for x in [q,r]],0)
                np.testing.assert_allclose(a,gaps[0]/gaps.sum(),atol=1.e-10)
        assert estimate(q,q,h,'pair_corr')==.5
        assert estimate(q,r,h*0,'pair_gap')==.5
    print('Checked pair gaps, 120 correlation optima, affine invariance and degenerate cases')


def dense():
    rng=np.random.default_rng(1481)
    for _ in range(6):
        n,limit,batch=38,30,5
        y=rng.integers(0,5,size=n)
        k=rng.integers(0,5,size=(n,n))
        np.fill_diagonal(k,7)
        z,x=rng.normal(size=(n,6)),rng.normal(size=(n,9))
        for f in [z,x]:f/=np.linalg.norm(f,axis=1,keepdims=True)
        q,r=(z@z.T)**2,(x@x.T)**2
        for rule in [PARENT,*RULES]:
            asked=[]
            def ask(ids):
                assert len(ids)==batch
                asked.extend(ids)
                return y[ids]
            mix=Mix(x,ask,rule,limit)
            actual=select(csr_matrix(k),z,'live_product',mix.signal,limit=limit,batch=batch,
                                    overlap=None if rule==PARENT else mix,increment=mix.increment)
            ids=[]
            a=.5
            for step in range(limit):
                if step and step%batch==0 and rule!=PARENT:
                    i,j=np.asarray(ids)[np.array(np.tril_indices(step,k=-1))]
                    h=(y[i]==y[j]).astype(float)
                    a=estimate(q[i,j],r[i,j],h,rule)
                m=(a*q[ids]+(1-a)*r[ids]).sum(axis=0)
                w=np.rint(100000/(1+m)).astype(np.int64)
                gains=np.maximum(0,k-k[ids].max(axis=0,initial=0))@w
                gains[ids]=-1
                ids.append(gains.argmax())
            np.testing.assert_array_equal(actual,ids)
            if rule!=PARENT:np.testing.assert_array_equal(asked,actual[:-batch])
            else:assert not asked
    print('Verified all 18 dense replays and label-reveal schedules')


def frozen():
    import pandas as pd
    import pair_mix as p
    p.lock()
    q=pd.read_csv(p.HERE/'pair_mix_trials.csv')
    locks=pd.read_csv(p.HERE/'pair_mix_lock.csv')
    assert len(q)==300
    assert len(locks.merge(q,on=['bank','condition','method','seed','budget','membership_key','annotation_sha256'],
                           validate='one_to_one'))==190
    for b in p.BANKS:
        a=p.parent(b)
        for c in p.cases(b):
            for m in RULES:
                ids=p.history(b,c,m)
                g=q[q.bank.eq(b)&q.condition.eq(c)&q.method.eq(m)]
                assert len(g)==20
                for r in g.itertuples():
                    assert len(np.setdiff1d(ids[:r.budget],a[:r.budget]))==r.changed
    print('Pair support histories, coefficients and matching prefixes verified')


if __name__=='__main__':
    check_math()
    dense()
    frozen()
