"""Test fast ranks against exact averages and distances, including duplicate images."""
import numpy as np
from class_rank import ranks


def direct(x, ids, labels, leader):
    result=[]
    for j,c in enumerate(leader):
        points=x[np.r_[ids[labels==c], j]]
        sq=((points-points.mean(axis=0))**2).sum(axis=1)
        result.append(np.mean(sq<=sq[-1]+1.e-12))
    return np.array(result)


def math_check():
    rng=np.random.default_rng(83993)
    for t in range(20):
        x=rng.normal(size=(103,16))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        x[1:4]=x[0]
        ids=np.arange(t*4)
        labels=rng.integers(0,7,size=len(ids))
        leader=rng.integers(0,9,size=len(x))
        expected=direct(x,ids,labels,leader)
        order=rng.permutation(len(ids))
        actual=ranks(x,ids[order],labels[order],leader)
        np.testing.assert_allclose(actual,expected,atol=1.e-12)
        assert (actual>0).all() and (actual<=1).all()
    print('Checked 2,060 literal rank calculations, empty classes, ties and ordering')


def sources():
    import rank_source as study
    rng=np.random.default_rng(536)
    x=rng.normal(size=(58,7))
    x=study.pilot.unit(x)
    f=study.pilot.unit(x-x.mean(0))
    labels=rng.integers(0,7,size=len(x))
    ids=rng.permutation(len(x))
    for rule in study.RULES:
        events=[]
        def ask(new):
            events.extend(new)
            return labels[new]
        query=study.Query(rule,x,f,ask)
        for n in [8,16,24,32]:
            got=query(None,ids[:n],None)
            np.testing.assert_array_equal(events,ids[:n])
            seen=labels[ids[:n]]
            if rule=='nearest_label':
                winners=seen[np.argmin(((x[:,None,:]-x[ids[:n]][None,:,:])**2).sum(2),axis=1)]
            else:
                cls=np.unique(seen)
                centroids=np.array([f[ids[:n][seen==c]].mean(0) for c in cls])
                winners=cls[(f@study.pilot.unit(centroids).T).argmax(axis=1)]
            np.testing.assert_allclose(got,direct(f,ids[:n],seen,winners))
    print('Two cheaper predictions verified with literal class means, distances and batch access')


def records():
    import pandas as pd
    import class_rank
    import rank_source
    from consensus import HERE, BANKS, cases
    from consensus_cpu import history, PAIR
    for study,control,ref in [(class_rank,history,'calibrated'),(rank_source,class_rank.history,'rank_only')]:
        study.lock()
        p=pd.read_csv(HERE/f'{study.__name__}_lock.csv')
        d=pd.read_csv(HERE/f'{study.__name__}_trials.csv')
        assert len(d.merge(p,on=PAIR,validate='one_to_one'))==190
        assert len(d)==300 and p.mean_rank.between(0,1).all() and p.full_weight.between(0,1).all()
        assert d[d.budget.eq(100)].groupby(['bank','condition']).membership_key.nunique().eq(1).all()
        for b in BANKS:
            for c in cases(b):
                a=control(b,c,ref)
                for m in study.RULES:
                    ids=study.history(b,c,m)
                    np.testing.assert_array_equal(a[:100],ids[:100])
                    t=d[d.bank.eq(b)&d.condition.eq(c)&d.method.eq(m)]
                    assert len(t)==20
                    for row in t.itertuples():
                        assert row.changed==len(np.setdiff1d(ids[:row.budget],a[:row.budget]))
    print('All 20 new trajectories, first batches, and reported labeled-set changes verified')


if __name__=='__main__':
    math_check()
    sources()
    records()
