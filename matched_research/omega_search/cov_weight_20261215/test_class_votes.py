"""Independent, exhaustive small greedy checks and archive-level pairing checks."""
import numpy as np
import pandas as pd
from scipy import sparse
from class_votes import Votes,weighted,RULES,VOLUME,HERE,sha,FIXED,cases,weights
from nearest_match import OwnerWeight,RULES as FREE
from noise_report import KEY
from pending_votes import acquire,loo

def dense(k,x,z,y,rule,batch):
    choose=[]
    coverage=np.zeros(len(z),dtype=int)
    for step in range(len(z)):
        if step%batch==0:
            weights=[]
            for j in range(len(z)):
                count=np.zeros(z.shape[1])
                for i in choose:count[y[i]]+=(z[i]@z[j])**2
                b,a=np.sort(count)[-2:]
                m=count.sum()
                if rule in FREE:
                    owner=max(choose,key=lambda i:x[i]@x[j]) if choose else None
                    q=max(0,z[owner]@z[j])**2 if choose else 0
                    w={'match':1/(1+q*m),'smoothed':1-q*m/(1+m),'mismatch':1-q}[rule]
                elif rule in VOLUME:
                    e=max(1,sum((a0@z[j])**2 for a0 in z)*z.shape[1]/len(z))
                    delta=m-(m-a)/e if rule=='blend' else min(e*a,m)
                    w=1/(1+delta)
                else:
                    w={'lead':1/(1+a-b),'leading':1/(1+a),'tail':(1+m-a)/(1+m)}[rule]
                weights.append(round(1e5*w))
        gain=np.maximum(k-coverage,0)@np.array(weights)
        gain[choose]=-1
        take=gain.argmax()
        choose.append(take)
        coverage=np.maximum(coverage,k[take])
    return choose

def tiny():
    for seed in range(12):
        p=np.random.default_rng(40+seed)
        n=29
        def unit(a):return a/np.linalg.norm(a,axis=1,keepdims=True)
        x=unit(p.normal(size=(n,6)))
        z=unit(p.normal(size=(n,4)))
        y=p.integers(4,size=n)
        k=p.integers(0,7,(n,n))
        k[2]=k[0]
        x[1]=x[0]
        t=sparse.csr_matrix(k)
        for m in RULES+VOLUME+FREE:
            expected=dense(k,x,z,y,m,4)
            asked=[]
            def ask(ids):
                assert tuple(ids)==tuple(expected[len(asked):len(asked)+4])
                assert not (set(asked)&set(ids))
                asked.extend(ids)
                return y[ids]
            weight=Votes(ask) if m in RULES+VOLUME else OwnerWeight(x)
            actual=weighted(t,z,m,expected[:4],n,4,weight)
            np.testing.assert_array_equal(actual,expected)
            if m in RULES+VOLUME:assert len(asked)==28
    for rule in RULES:
        np.testing.assert_allclose(weights(np.array([4.,2.]),np.array([0.,2.]),np.array([4.,4.]),rule),
                                   [1/5,dict(lead=1,leading=1/3,tail=3/5)[rule]])

def archives():
    for name in ('cv_pilot','cv_extra','cv_volume','match'):
        lock=pd.read_csv(HERE/f'{name}_lock.csv')
        assert len(lock)=={'cv_pilot':45,'cv_extra':160,'cv_volume':36,'match':25}[name]
        for b in FIXED:
            path='match_orders' if name=='match' else name
            ids=np.load(HERE/f'{path}_{b}.npz')
            unit=np.load(HERE/f'mix_orders_{b}.npz')['average3_directed']
            rows=lock[lock.bank.eq(b)]
            assert len(rows)==len(ids.files)
            for row in rows.itertuples():
                method=row.method if name=='match' else row.condition+'_'+row.method
                a=ids[method]
                assert len(a)==len(np.unique(a))==2000 and sha(a)==row.order_digest
                np.testing.assert_array_equal(a[:100],unit[:100])
            if name in ('cv_pilot','cv_volume'):assert set(rows.condition)==set(cases(b))
    for tag,n in [('match',4900),('cv',4460)]:
        trials=pd.read_csv(HERE/f'{tag}_trials.csv')
        assert len(trials)==n and trials.one_nn.between(0,100).all() and not trials.duplicated(KEY+['method']).any()
        assert trials.seed.eq(0).all() and trials.groupby(KEY).annotation_sha256.nunique().eq(1).all()
        pins=trials[trials.budget.eq(100)]
        assert pins.groupby(KEY).membership_key.nunique().eq(1).all()
        assert trials.groupby(KEY[:2]+['method']).size().eq(20).all()
        assert trials.changed.between(0,trials.budget-100).all()

def direct():
    lock=pd.read_csv(HERE/'direct_votes_lock.csv')
    raw=pd.read_csv(HERE/'direct_trials.csv')
    assert len(lock)==56 and len(raw)==1120
    assert raw.groupby(KEY+['kernel']).method.nunique().eq(4).all()
    assert raw.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    for b in FIXED:
        ids=np.load(HERE/f'direct_votes_{b}.npz')
        for r in lock[lock.bank.eq(b)].itertuples():
            prefix=r.kernel+'_'+r.condition+'_'
            order=ids[prefix+r.method]
            parent=ids[prefix+'unit']
            assert sha(order)==r.order_digest and len(order)==len(np.unique(order))==2000
            np.testing.assert_array_equal(order[:100],parent[:100])
            q=raw[raw.bank.eq(b)&raw.kernel.eq(r.kernel)&raw.condition.eq(r.condition)&raw.method.eq(r.method)]
            assert q.annotation_sha256.eq(r.annotation_sha256).all() and len(q)==20
            for x in q.itertuples():assert len(np.setdiff1d(order[:x.budget],parent[:x.budget]))==x.changed

def pending():
    for seed in range(12):
        rng=np.random.default_rng(93+seed)
        n=24
        x=rng.normal(size=(n,6))
        z=x/np.linalg.norm(x,axis=1,keepdims=True)
        y=rng.integers(0,6,n)
        k=rng.integers(0,8,(n,n))
        k[3]=k[0]
        for b in (1,5,n):
            reference=[]
            cover=np.zeros(n,dtype=int)
            requests=[]
            for step in range(n):
                observed=step-step%b
                votes=np.zeros((6,n))
                for i in reference[:observed]:votes[y[i]]+=(z@z[i])**2
                worst=votes.max(axis=0)
                for i in reference[observed:]:worst+=(z@z[i])**2
                score=np.maximum(0,k-cover)@np.rint(1e5/(1+worst)).astype(np.int64)
                score[reference]=-1
                best=score.argmax()
                reference.append(best)
                cover=np.maximum(cover,k[best])
            def ask(ids):
                assert len(ids)==b and list(ids)==reference[len(requests):len(requests)+b]
                requests.extend(ids)
                return y[ids]
            got=acquire(sparse.csr_matrix(k),z,ask,n,b)
            np.testing.assert_array_equal(got,reference)
            assert len(requests)==((n-1)//b)*b
        truth=loo(z,np.arange(n),y)
        for j in range(n):
            v=np.zeros(6)
            for i in range(n):
                if j!=i:v[y[i]]+=(z[i]@z[j])**2
            assert truth[j]==(v.argmax()==y[j])
    pins=pd.read_csv(HERE/'pending_lock.csv')
    obs=pd.read_csv(HERE/'pending_trials.csv')
    assert len(pins)==27 and len(obs)==540
    assert obs.groupby(KEY).method.nunique().eq(3).all() and obs.seed.eq(0).all()
    assert obs.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    assert obs.validation.notna().eq(obs.budget.le(1400)).all()
    assert obs.changed.between(0,obs.budget-100).all()
    for r in pins.itertuples():
        ids=np.load(HERE/f'pending_{r.bank}.npz')
        a=ids[r.condition+'_'+r.method]
        assert sha(a)==r.order_digest and len(a)==len(np.unique(a))==2000
        np.testing.assert_array_equal(a[:100],ids[r.condition+'_now3'][:100])
        if r.method=='guard':np.testing.assert_array_equal(a,ids[r.condition+('_pending' if r.correct>50 else '_now3')])

def extensions():
    pins=pd.read_csv(HERE/'pending_noise_lock.csv')
    stop=pd.read_csv(HERE/'pending_stop_lock.csv').set_index('bank')
    assert len(pins)==49 and len(stop)==5 and not pins.duplicated(KEY[:2]).any()
    for b in FIXED:
        ids=np.load(HERE/f'pending_noise_{b}.npz')
        unit=np.load(HERE/f'pending_stop_{b}.npz')['ids']
        now=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        assert sha(unit)==stop.loc[b].order_digest and len(unit)==len(np.unique(unit))==2000
        np.testing.assert_array_equal(unit[:100],now[:100])
        for r in pins[pins.bank.eq(b)].itertuples():
            a=ids[r.condition]
            assert sha(a)==r.order_digest and len(a)==len(np.unique(a))==2000
            np.testing.assert_array_equal(a[:100],now[:100])
            if r.correct<=50:np.testing.assert_array_equal(a,now)
    for path in ['pending_extension','pending_stop']:
        trial=pd.read_csv(HERE/f'{path}.csv')
        assert len(trial)==980 and not trial.duplicated(KEY).any()
        assert len(trial.merge(pins,on=KEY[:2]+['seed','annotation_sha256'],validate='many_to_one'))==980
        assert trial.one_nn.between(0,100).all() and trial.changed.between(0,trial.budget-100).all()
    result=pd.read_csv(HERE/'class_comparison.csv')
    assert not result.duplicated(KEY[:2]+['method','metric','reference','limit']).any()
    focus=result[result.bank.isin(['byol','simclr','imagenet50'])]
    main=focus.query('condition=="clean" and reference=="originals" and method=="guard" and metric=="1NN"')
    assert main.groupby('limit').wins.sum().to_dict()=={1400:38,2000:56}

if __name__=='__main__':
    tiny()
    archives()
    direct()
    pending()
    extensions()
    print('132 dense traversals, restricted annotation access, 403 order entries and 12,980 checkpoint rows passed.')
