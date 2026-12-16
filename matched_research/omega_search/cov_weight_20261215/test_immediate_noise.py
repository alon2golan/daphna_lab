"""Check the projection formula against enumeration, then reconcile all reported draw averages."""
import numpy as np
import pandas as pd
from immediate_noise import HERE,FIXED,SEED,REPS,BUDGETS,METHODS,matrix,score,KEY,full_draws

def verify():
    # The label held by representative zero is used three times.
    owners=np.array([0,0,0,1])
    truth=np.array([0,0,2,1])
    clean=np.array([0,1])
    h=matrix(owners,truth,3,2)
    assert score(h,clean)==75
    possibilities=np.array([[1,1],[2,1],[0,0],[0,2]])
    seen=score(h,possibilities)
    np.testing.assert_array_equal(seen,[100*np.mean(y[owners]==truth) for y in possibilities])
    np.testing.assert_allclose(seen.mean(),.5*75+.5*25/2)
    vector=np.arange(1000)%100
    for case in ('sym20','asym50'):
        draws,rho=full_draws('byol',vector,(vector+1)%100,case,reps=10)
        assert np.array_equal(draws,full_draws('simclr',vector,(vector+1)%100,case,reps=10)[0])
        if case=='sym20':np.testing.assert_array_equal((draws!=vector).sum(1),200)
        else:assert ((draws==vector)|(draws==(vector+1)%100)).all()
    audit=pd.read_csv(HERE/'fixed_noise_raw.csv')
    ana=pd.read_csv(HERE/'fixed_noise.csv')
    assert len(audit)==8820 and len(ana)==1960
    hashes=[]
    for b in FIXED:
        record=pd.read_csv(HERE/f'noise_hash_{b}.csv')
        assert record.seed.eq(SEED).all() and record.draws.eq(REPS).all()
        if b!='imagenet50':hashes.append(record.sha256.tolist())
        simulations=np.load(HERE/f'fixed_noise_{b}.npz')
        clean=simulations['clean'][:,:,0]
        for c in simulations.files:
            a=simulations[c]
            expected=audit[audit.bank.eq(b)&audit.condition.eq(c)].pivot(index='method',columns='budget',values='expected').loc[METHODS].to_numpy()
            if c.startswith('sym'):
                rho=int(c[-2:])/100
                classes=50 if b=='imagenet50' else 100
                if classes==50:rho=round(64274*rho)/64274
                np.testing.assert_allclose(expected,clean*(1-rho)+(100-clean)*rho/(classes-1),atol=1e-7)
            elif c in ('clean','cifar100n'):
                np.testing.assert_allclose(a[:,:,0],expected)
            for name in ('now3','now1'):
                s=ana[ana.bank.eq(b)&ana.condition.eq(c)&ana.geometry.eq(name)].sort_values('budget')
                assert list(s.budget)==list(BUDGETS)
                m=METHODS.index(name)
                np.testing.assert_allclose(s.gain,expected[m]-expected[:4].max(axis=0),atol=1e-7)
                d=a[m]-a[:4].max(axis=0)
                np.testing.assert_allclose(s.win_all,(d.round(6)>0).mean(axis=1))
                np.testing.assert_allclose(s.draw_gain,d.mean(axis=1),atol=1e-7)
    assert all(h==hashes[0] for h in hashes)
    print('Verified exact symmetric expectations, paired noise vectors, 200 draws and every per-draw comparison.')
if __name__=='__main__':verify()
