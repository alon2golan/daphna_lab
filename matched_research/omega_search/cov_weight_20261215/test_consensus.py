"""Analytic agreement identity and checks on actual locked acquisition trajectories."""
import numpy as np
import pandas as pd
from consensus import METHODS,BANKS,HERE,cases,sha,multiplier
from consensus_cpu import history,reference


def check():
    for k in [2,5,50,100]:
        rng=np.random.default_rng(505+k)
        scores=rng.uniform(size=(50,k))
        scores/=scores.sum(1,keepdims=True)
        scores[:2]=1./k
        winner=scores.argmax(1)
        sorted_probs=np.sort(scores,axis=1)
        m=1.-sorted_probs[:,-1]+sorted_probs[:,-2]
        for labels in [winner,(winner+1)%k,rng.integers(0,k,len(scores))]:
            residual=scores.copy()
            ii=np.arange(len(labels))
            residual[ii,labels]=-np.inf
            advantage=scores[ii,labels]-residual.max(1)
            check=multiplier('consensus',m,winner,labels)
            np.testing.assert_allclose(check,1-np.maximum(0,advantage),atol=1e-12)
            np.testing.assert_array_equal(multiplier('calibrated',m,winner,labels),m)
            assert np.all(check>=m-1e-12)
    locked=pd.read_csv(HERE/'consensus_lock.csv')
    raw=pd.read_csv(HERE/'consensus_trials.csv')
    assert len(locked)==190 and len(raw)==270
    for b in BANKS:
        refs=reference(b)
        for c in cases(b):
            d=locked[locked.bank.eq(b)&locked.condition.eq(c)]
            u=raw[raw.bank.eq(b)&raw.condition.eq(c)]
            r=refs[refs.condition.eq(c)]
            paired=u[u.method.eq('published')].merge(r,on=['budget','annotation_sha256','membership_key','seed'],validate='one_to_one')
            assert len(paired)==14
            np.testing.assert_allclose(paired.one_nn_x,paired.one_nn_y,atol=1e-6)
            parent=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
            for m in METHODS:
                path=history(b,c,m)
                np.testing.assert_array_equal(path[:100],parent[:100])
                pins=d[d.method.eq(m)]
                assert pins.order_digest.eq(sha(path)).all()
                assert pins.temperature.isin([.5,1.,2.,4.,8.,16.,32.]).all()
                assert pins.disagreement.between(0,1).all()
                assert np.all(pins.mean_uncertainty>=pins.mean_margin_uncertainty-1e-8)
                t=u[u.method.eq(m)]
                assert t.budget.tolist()==list(range(100,2001,100))
                assert pins.membership_key.tolist()==t.membership_key.tolist()[:-1]
                for row in t.itertuples():
                    n=row.budget
                    assert row.vs_immediate==len(np.setdiff1d(path[:n],parent[:n]))
            a,both=[history(b,c,m) for m in METHODS]
            assert len(np.setdiff1d(a[:1400],both[:1400]))>0
    print('Margin identity, 190 calibrated prefixes, 10 order locks and 70 released memberships passed')


if __name__=='__main__':
    check()
