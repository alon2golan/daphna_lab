"""Independent dense reference, overlap algebra and saved-order integrity tests."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import class_pair
import scarce
import scarce_noise as noise
from scarce import HERE,select


def numerical():
    rng=np.random.default_rng(153)
    # Small example with same, reversed, one and no overlapping classes.
    probe=SimpleNamespace(leader=np.array([0,1,0,3,1,1]),rival=np.array([1,0,4,2,2,4]))
    pair=class_pair.Overlap(probe,'pair')
    np.testing.assert_array_equal(pair.coefficient(0),[1,1,.25,0,.25,.25])
    z=rng.normal(size=(69,6))
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    anchor=rng.random((8,len(z))).argsort(axis=0)[:2]
    probe.leader,probe.rival=anchor
    ids=rng.permutation(len(z))[:16]
    for rule in class_pair.RULES:
        v=class_pair.Overlap(probe,rule)
        if rule=='pair':
            d=(np.eye(8)[probe.leader]-np.eye(8)[probe.rival])/np.sqrt(2)
        else:
            d=np.eye(8)[probe.leader]
        expected=np.square((z[ids]@z.T)*(d[ids]@d.T))
        np.testing.assert_allclose(v.rebuild(z,ids),expected.sum(0),rtol=1e-12,atol=1e-14)
        for r,i in enumerate(ids):
            np.testing.assert_allclose((z@z[i])**2*v.coefficient(i),expected[r],atol=1e-14)
    k=rng.integers(0,100001,size=(len(z),len(z)))
    k[k<60000]=0
    d=k.sum(axis=0)/1e5
    u=rng.random(len(d))
    w,_=scarce.adjustment(d,u,'equal')
    np.testing.assert_allclose(d*w,d.min()*u)
    w,a=scarce.adjustment(d,u,'confidence')
    np.testing.assert_allclose(w/u,(d.min()/d)**a)
    np.testing.assert_allclose(scarce.adjustment(d,np.ones_like(u),'confidence')[0],1.)
    # Change every prediction each batch. Reference exhaustively recomputes
    # support, uncovered gain and tie breaks at every step.
    batch=7
    fits={n:(rng.random(len(z)),rng.random((8,len(z))).argsort(axis=0)[:2])
          for n in range(batch,56,batch)}
    for rule in ['calibrated',*scarce.RULES,*class_pair.RULES]:
        overlap=class_pair.Overlap(probe,rule) if rule in class_pair.RULES else None
        def evidence(graph,ids,unused):
            u,top=fits[len(ids)]
            probe.leader,probe.rival=top
            return u if overlap else scarce.adjustment(d,u,rule)[0]
        order=select(csr_matrix(k),z,'live_product',evidence,limit=56,batch=batch,overlap=overlap)
        choice=[]
        for n in range(len(order)):
            if n%batch==0:
                factor=np.ones(len(z))
                alignment=np.ones(k.shape)
                if n:
                    u,(a,b)=fits[n]
                    factor=u.copy()
                    if rule=='pair':
                        t=(np.eye(8)[a]-np.eye(8)[b])/np.sqrt(2)
                        alignment=(t@t.T)**2
                    if rule=='winner':alignment=a[:,None]==a[None,:]
                    if rule=='equal':factor*=d.min()/d
                    if rule=='confidence':factor*=(d.min()/d)**(1-u.mean())
            support=((z[choice]@z.T)**2*alignment[choice]).sum(0)
            w=np.rint(1e5*factor/(1+support)).astype(np.int64)
            score=np.maximum(0,k-k[choice].max(0,initial=0))@w
            score[choice]=-1
            choice.append(score.argmax())
        np.testing.assert_array_equal(order,choice)
    print('All five dense and lazy trajectories matched')


def archive():
    for study in [scarce,class_pair]:
        study.lock()
        t=pd.read_csv(HERE/f'{study.__name__}_trials.csv')
        for b in study.BANKS:
            for c in study.cases(b):
                baseline=study.control(b,c,'calibrated')
                for m in study.RULES:
                    path=study.history(b,c,m)
                    np.testing.assert_array_equal(baseline[:100],path[:100])
                    g=t[t.bank.eq(b)&t.condition.eq(c)&t.method.eq(m)]
                    assert len(g)==20
                    for r in g.itertuples():
                        assert r.changed==len(np.setdiff1d(path[:r.budget],baseline[:r.budget]))
                    assert g.changed.max()>0
    print('Both locks, all 20 orders and every acquisition count verified')


def noisy():
    noise.lock()
    noise.pair_lock()
    t=pd.concat([pd.read_csv(HERE/f'noisy_{k}_trials.csv') for k in ['pair','share']])
    paths=t[t.method.isin([*noise.RULES,*class_pair.RULES])]
    assert len(paths)==448
    assert paths[paths.budget.eq(100)].groupby(noise.KEY).membership_key.nunique().eq(1).all()
    for b in noise.BANKS:
        for c in noise.cases(b):
            g=paths[paths.bank.eq(b)&paths.condition.eq(c)]
            def read(method):
                if c==noise.HUMAN:
                    return noise.order(b,c,method,None,None)
                prefix='noisy_pair' if method in class_pair.RULES else 'noisy_share'
                return np.load(HERE/f'{prefix}_{b}_{c}_{method}.npz')['ids']
            parent=read('calibrated')
            for rule in [*noise.RULES,*class_pair.RULES]:
                a=read(rule)
                np.testing.assert_array_equal(parent[:100],a[:100])
                for row in g[g.method.eq(rule)].itertuples():
                    n=row.budget
                    assert row.changed==len(np.setdiff1d(a[:n],parent[:n]))
    print('All 24 synthetic orders and eight human reuses verified')


if __name__=='__main__':
    numerical()
    archive()
    noisy()
