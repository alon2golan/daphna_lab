"""Dense identities, greedy replay, strict membership and locked orders."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from mass_balance import ALL,HERE,KEY,product,factor,immediate,history,lock,screen
import mass_shrink as ms
import mass_half as half
import mass_direct as direct
import mass_means as means
import resolved
from consensus import select


def dense():
    rng=np.random.default_rng(123)
    z=rng.normal(size=(40,8))
    z/=np.linalg.norm(z,axis=1)[:,None]
    k=rng.integers(0,100001,size=(len(z),len(z)))
    k[k<45000]=0
    h=len(z)/z.shape[1]
    q=np.square(z@z.T)
    e=q.sum(1)/h
    np.testing.assert_allclose(product(z,e),q@e)
    proj=z@np.linalg.inv(z.T@z)@z.T
    np.testing.assert_allclose(proj@proj,proj,atol=1.e-12)
    expected={'now3':q,'density3':q/e[None,:],'source':q/e[:,None],
              'projected':h*np.square(proj)/proj.diagonal()[:,None]}
    raw=q.copy()
    for _ in range(140):
        raw*=h/raw.sum(1)[:,None]
        raw*=h/raw.sum(0)[None,:]
    expected['balanced']=raw
    ratio=np.linalg.eigvalsh(z.T@z)
    rho=ratio.sum()**2/np.square(ratio).sum()/len(ratio)
    expected.update(dimension=q*(1-rho+rho/e[:,None]),narrow=q/np.minimum(1,e[:,None]),
                    broad=q/np.maximum(1,e[:,None]))
    source=q/e[:,None]
    expected.update(midpoint=(source+q)/2,geometric=np.sqrt(source*q),
                    harmonic=2*q*source/np.maximum(source+q,1.e-40))
    for m,item in expected.items():
        if m in means.RULES:
            v,f,den=z,means.factors(z)[m],None
        elif m in ms.NEW:
            v,f,den=z,ms.multiplier(e,m),None
        else:v,f,den=factor(z,m)
        matrix=np.square(v@v.T)
        if f is not None:matrix*=f[:,None]
        if den is not None:matrix/=den[None,:]
        np.testing.assert_allclose(matrix,item,rtol=1.e-8,atol=1.e-12)
        if m in ('balanced','projected','source'):
            np.testing.assert_allclose(matrix.sum(1),h,rtol=1.e-8)
        if m in ('balanced','density3'):
            np.testing.assert_allclose(matrix.sum(0),h,rtol=1.e-8)
        actual=immediate(csr_matrix(k),v,limit=31,source_scale=f,normalizer=den)
        chosen=[]
        for _ in range(len(actual)):
            w=np.rint(100000/(1+item[chosen].sum(0))).astype(np.int64)
            gains=np.maximum(k-k[chosen].max(axis=0,initial=0),0)@w
            gains[chosen]=-1
            chosen.append(gains.argmax())
        np.testing.assert_array_equal(chosen,actual)
        if m in direct.RULES:
            counter=direct.Count(z,m)
            for i,s in enumerate(chosen,1):
                want=np.rint(100000/(1+item[chosen[:i]].sum(0))).astype(np.int64)
                np.testing.assert_array_equal(counter.update(s),want)
    # Independent dense recomputation of confidence terms including boundaries.
    frozen={j:rng.random(len(z)) for j in range(5,31,5)}
    for m in resolved.RULES:
        fn=lambda u,s:resolved.discount(m,u,s)
        fast=select(csr_matrix(k),z,'live_product',lambda z,ids,r:frozen[len(ids)],
                    limit=31,batch=5,discount=fn)
        chosen=[]
        for tick in range(len(fast)):
            s=q[chosen].sum(axis=0)
            w=1/(1+s)
            if tick>=5:
                u=frozen[(tick//5)*5]
                lower=1/(1+s*(1-u))
                upper=u+(1-u)*w
                assert (lower<=upper+1e-12).all()
                w=lower if m=='resolved' else upper
            score=np.maximum(k-k[chosen].max(axis=0,initial=0),0)@np.rint(100000*w).astype(np.int64)
            score[chosen]=-1
            chosen.append(score.argmax())
        np.testing.assert_array_equal(chosen,fast)
    print('Projection, equal totals, fixed means, participation ratio and exhaustive greedy replays passed')


def orders():
    lock()
    ms.lock()
    direct.lock()
    means.lock(False)
    means.lock(True)
    resolved.lock()
    assert screen.choice()=='source' and ms.screen.choice()=='dimension'
    assert means.screen.choice()=='geometric'
    for study in [screen,ms.screen,means.screen]:
        trial=pd.read_csv(HERE/f'{study.stem}_trials.csv')
        for b in ALL:
            parent=history(b,'now3')
            for m in study.new:
                a=study.history(b,m)
                t=trial[trial.bank.eq(b)&trial.method.eq(m)]
                for n,rows in t.groupby('budget'):
                    assert rows.changed.eq(len(np.setdiff1d(a[:n],parent[:n]))).all()
                    if b!='imagenet50':assert 'cifar100n' in rows.condition.tolist()
    for b in ALL:
        reduced=np.load(HERE/f'mass_subsets_{b}.npz')
        original=np.load(HERE/f'immediate_pools_{b}.npz')
        for seed in means.SEEDS:
            key=f'{seed}_now3'
            np.testing.assert_array_equal(reduced[key],original[key])
    for b in half.BANKS:
        transfer=np.load(HERE/f'mass_direct_{b}.npz')
        frozen=np.load(HERE/f'ball_repair_{b}.npz')
        for k in direct.KERNELS:
            anchor=frozen[k+'_unit']
            np.testing.assert_array_equal(transfer[k+'_unit'],anchor)
            for m in direct.RULES:
                a=transfer[k+'_'+m]
                assert len(a)==len(np.unique(a))==2000
                np.testing.assert_array_equal(a[:100],anchor[:100])
        pools=[]
        for h in (0,1):
            p=np.load(HERE/f'half_pool_{b}_{h}.npz')
            pools.append(p['eligible'])
            pin=pd.read_csv(HERE/'mass_half_lock.csv')
            for m in half.RULES:
                a=np.load(HERE/f'mass_half_{b}_{h}.npz')[m]
                r=pin[pin.bank.eq(b)&pin.half.eq(h)&pin.method.eq(m)]
                assert len(r)==len(half.hp.cases(b)) and r.eligible_sha.eq(half.sha(pools[-1])).all()
                assert r.order_digest.eq(half.sha(a)).all() and a[0]==p['now3'][0]
        assert np.intersect1d(*pools).size==0
    print('Support changes, calibration prefixes and disjoint acquisition pools verified')


if __name__=='__main__':
    dense()
    orders()
