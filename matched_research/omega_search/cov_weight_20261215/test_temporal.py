"""Verify the compressed two-round distribution, acquisition data and evaluator pairing."""
import numpy as np
import pandas as pd

import temporal
from consensus import HERE,BANKS,cases,pilot
from consensus_cpu import history as control
from transfer_cpu_report import PAIR


def algebra():
    rng=np.random.default_rng(23061)
    for c in [2,3,50,100]:
        old,new=rng.uniform(0,1,(2,1000))
        old[:5]=[0.,0.,.25,1.,.5]
        new[:5]=[1.,0.,.75,1.,.9]
        a,b=rng.integers(0,c,(2,len(old)))
        a[:5]=0
        b[:5]=[0,1,1,0,1]
        z=np.eye(c)
        q=old[:,None]/c+(1-old[:,None])*z[a]
        r=new[:,None]/c+(1-new[:,None])*z[b]
        avg=np.sort((q+r)/2,axis=1)
        value=temporal.margin('two_round',old,new,a!=b)
        mean=temporal.margin('mean_unc',old,new,a!=b)
        np.testing.assert_allclose(value,1-avg[:,-1]+avg[:,-2],atol=1.e-13)
        np.testing.assert_allclose(value-mean,np.minimum(1-old,1-new)*(a!=b),atol=1.e-13)
        assert (value>=0).all() and (value<=1).all()
        np.testing.assert_allclose(value,temporal.margin('two_round',new,old,a!=b))
        np.testing.assert_allclose(value[a==b],mean[a==b])
    print('Verified 4,000 projected pairs, disagreement bonus, symmetry and ties')


def frozen():
    temporal.lock()
    trial=pd.read_csv(HERE/'temporal_trials.csv')
    assert len(trial)==300 and trial.seed.eq(0).all()
    assert trial[trial.budget.le(200)].groupby(['bank','condition','budget']).membership_key.nunique().eq(1).all()
    lock=pd.read_csv(HERE/'temporal_lock.csv')
    assert len(lock)==190 and lock.mean_multiplier.between(0,1).all() and lock.fraction_changed.between(0,1).all()
    for b in BANKS:
        for c in cases(b):
            earlier=control(b,c,'calibrated')
            for m in temporal.RULES:
                ids=temporal.history(b,c,m)
                t=trial[trial.bank.eq(b)&trial.condition.eq(c)&trial.method.eq(m)]
                assert len(t)==20 and t.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
                for r in t.itertuples():
                    assert r.changed==len(np.setdiff1d(ids[:r.budget],earlier[:r.budget]))
            p=lock[lock.bank.eq(b)&lock.condition.eq(c)&lock.budget.eq(200)].set_index('method')
            assert p.membership_key.nunique()==p.temperature.nunique()==p.fraction_changed.nunique()==1
            assert p.loc['two_round','mean_multiplier']>=p.loc['mean_unc','mean_multiplier']
    f=pd.read_csv(HERE/'temporal_mlp.csv')
    assert len(f)==len(f.merge(trial,on=PAIR,validate='one_to_one'))==140
    parent=pd.read_csv(HERE/'consensus_readouts.csv').query("method=='calibrated'")
    q=f[f.budget.le(200)].merge(parent,on=[k for k in PAIR if k!='method'],validate='many_to_one')
    assert len(q)==20
    np.testing.assert_allclose(q.cpu_mlp_x,q.cpu_mlp_y,atol=1.e-7)
    print('Verified every temporal membership, both shared batches and 140 matched MLP fits')


def paired_noise():
    from endpoint_noise import CENTER, TWO_ROUND, CLASS_RANK, RATES, lock
    for study in [CENTER,TWO_ROUND,CLASS_RANK]:
        lock(study)
        t=pd.read_csv(HERE/f'{study.stem}_trials.csv')
        m=pd.read_csv(HERE/f'{study.stem}_mlp.csv')
        assert len(t)==112 and len(t.merge(m,on=PAIR,validate='one_to_one'))==len(m)==24
        assert t[t.budget.le(study.prefix)].changed.eq(0).all()
        for b in BANKS:
            for c in RATES:
                ids=np.load(HERE/f'{study.stem}_{b}_{c}.npz')['ids']
                parent=np.load(HERE/f'noisy_share_{b}_{c}_calibrated.npz')['ids']
                np.testing.assert_array_equal(ids[:study.prefix],parent[:study.prefix])
                rows=t[t.bank.eq(b)&t.condition.eq(c)]
                assert len(rows)==14
                for r in rows.itertuples():
                    assert r.changed==len(np.setdiff1d(ids[:r.budget],parent[:r.budget]))
        assert (HERE/'noisy_endpoint_npc.csv').read_bytes()==(HERE/f'{study.stem}_npc.csv').read_bytes()
    print('Verified all 18 synthetic orders, early parent replays, matched heads and NPC scores')


if __name__=='__main__':
    algebra()
    frozen()
    paired_noise()
