"""Verify weight identities, immutable trajectories, greedy optimality at each step."""
import math
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cover_chance import HERE,BANKS,KERNELS,RULES,Count,cover,poisson
from cover_chance_score import orders
from ball_repair import quality,Repair
from ball_repair_score import check


def small():
    m=np.array([0.,1e-15,0.1,0.6,1.,4.,13.,32.])
    exact=sum(np.exp(-m)*m**k/float(math.factorial(k+1)) for k in range(150))
    np.testing.assert_allclose(poisson(m),exact,atol=1e-13)
    assert np.all(poisson(m)>=1/(1+m)-1e-14)
    rng=np.random.default_rng(128)
    for i in range(5):
        x=rng.normal(size=(28,7))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        z=rng.normal(size=(28,4))
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        g=csr_matrix((x@x.T>.12).astype('i'))
        p=np.clip(z@z.T,0,1)**2
        R=quality(g,z)
        np.testing.assert_allclose(R,(g.toarray()*p).sum(1)/np.asarray(g.sum(1)).ravel(),atol=2e-7)
        for rule in ['quality','miss','repair']:
            fn=Repair(x,R)
            path=rng.permutation(len(x))
            for n in [2,4,7]:
                ids=path[:n]
                best=ids[(x@x[ids].T).argmax(axis=1)]
                miss=1-p[np.arange(len(x)),best]
                np.testing.assert_allclose(fn(z,ids,rule),{'miss':miss,'quality':R,'repair':R*miss}[rule],atol=1e-13)
        k=rng.integers(1,200,(28,28))
        np.fill_diagonal(k,201)
        for rule in RULES:
            for start in [[],[4,7,6]]:
                ids=list(start)
                seen=np.max(k[ids],axis=0) if ids else np.zeros(len(x))
                actual=cover(csr_matrix(k),z,rule,start=start,limit=19)
                while len(ids)<19:
                    u=p[ids]
                    w={'poisson':poisson(u.sum(0)),'positive':1/(1+u.sum(0)),
                       'independent':(1-u).prod(0),'threshold':1-u.max(axis=0,initial=0)}[rule]
                    if rule!='independent':w=np.rint(w*100000)
                    score=np.maximum(0,k-seen)@w
                    score[ids]=-1
                    pick=score.argmax()
                    ids.append(pick)
                    seen=np.maximum(seen,k[pick])
                np.testing.assert_array_equal(ids,actual)
    print('Poisson expectation, factor controls and 40 dense greedy replays passed')


def archives():
    t=pd.read_csv(HERE/'ball_repair_trials.csv')
    r=check(t)
    pd.testing.assert_frame_equal(r,pd.read_csv(HERE/'ball_repair_summary.csv'),atol=1e-6)
    d=pd.read_csv(HERE/'cover_chance_trials.csv')
    assert len(d)==6960 and d.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    for b in BANKS:
        arr=orders(b)
        first=np.load(HERE/f'ball_repair_{b}.npz')
        for k in KERNELS:
            parent=arr['shared_positive'] if k=='shared' else first[k+'_unit']
            for m in RULES:
                a=arr[k+'_'+m]
                part=d[d.bank.eq(b)&d.kernel.eq(k)&d.method.eq(m)]
                assert len(a)==len(np.unique(a))==2000
                for n,g in part.groupby('budget'):
                    assert g.changed.eq(len(np.setdiff1d(a[:n],parent[:n]))).all()
    print('36 acquisition histories, 4,640 ball measurements and 6,960 count measurements passed')


if __name__=='__main__':
    import sys
    small()
    if 'small' not in sys.argv:archives()
