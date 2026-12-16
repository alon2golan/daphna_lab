"""Independent target formulas, vote ordering, restricted label access and archive checks."""
import numpy as np
import pandas as pd
from scipy import sparse
from evidence import HERE,FIXED,RULES,Evidence,margin_weight,weighted,sha
from evidence_blend import Blended,RULES as COMBOS
from noise_report import KEY

def slow(z,x,ids,labels,rule):
    if rule=='ridge':
        w=x[ids]@x[ids].T
        mat=x@x[ids].T@np.linalg.inv(w+np.eye(len(w)))
    elif rule in ['count','effective']:mat=(z@z[ids].T)**2
    else:mat=np.maximum(0,x@x[ids].T)**2
    rows=[]
    for j,t in enumerate(mat):
        v=np.array([sum(t[labels==c]) for c in range(z.shape[1])])
        a,b=sorted(range(len(v)),key=lambda c:-v[c])[:2]
        power=v[a]+v[b] if rule=='count' else sum(t[i]**2 for i in range(len(t)) if labels[i] in {a,b})
        u=power/(power+(v[a]-v[b])**2) if power else 1.
        m=sum((z[j]@z[i])**2 for i in ids)
        if rule=='times':u=u/(1+m)
        elif rule=='added':u=u/(1+m*u)
        elif rule=='boost':u=(1+u)/(1+m)
        rows.append(u)
    return np.array(rows)

def tiny():
    seed=np.random.default_rng(515996)
    votes=np.array([[4.,4.,2.,0.,-2.],[0.,0.,2.,0.,-1.],[0.,0.,0.,0.,-1.]])
    squares=np.array([[16.,4.,2.,0.,4.],[0.,0.,2.,0.,1.],[0.,0.,0.,0.,1.]])
    np.testing.assert_allclose(margin_weight(votes,squares),[.5,.2,1,1,1])
    np.testing.assert_allclose(margin_weight(votes[:,:4]),[.2,.2,1,1])
    for trial in range(12):
        n=23
        def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
        z=unit(seed.normal(size=(n,5)))
        x=unit(seed.normal(size=(n,11)))
        y=seed.integers(5,size=n)
        k=seed.integers(0,5,size=(n,n))
        k[0]=k[1]
        for rule in RULES+COMBOS:
            queried=[]
            first=np.arange(3)
            def ask(indices):
                assert not set(queried)&set(indices) and len(indices)==3
                queried.extend(indices)
                return y[indices]
            fn=(Blended if rule in COMBOS else Evidence)(x.astype('f'),ask)
            def verify(z,ids,tag):
                actual=fn(z,ids,tag)
                np.testing.assert_array_equal(ids,queried)
                expected=slow(z,x,ids,y[ids],tag)
                np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=3e-6)
                return actual
            order=weighted(sparse.csr_matrix(k),z,rule,first,n,3,verify)
            assert len(order)==len(np.unique(order))==n
            np.testing.assert_array_equal(order[:-2],queried)
            assert np.array_equal(order[:3],first)

def histories():
    seen=0
    for phase,size in [('pilot',20),('blend',15),('extend',4),('extra',40),('direct',14),('product',14),('hold',4),('noisy',40)]:
        f=pd.read_csv(HERE/f'evidence_{phase}_lock.csv')
        raw=pd.read_csv(HERE/f'evidence_{phase}_trials.csv')
        keys=KEY+['method']+(['kernel'] if phase in ('direct','product') else [])
        assert len(f)==size and len(raw)==size*20 and not raw.duplicated(keys).any()
        assert raw.seed.eq(0).all() and raw.one_nn.between(0,100).all()
        for b,g in f.groupby('bank'):
            ids=np.load(HERE/f'evidence_{phase}_{b}.npz')
            old=np.load(HERE/f'direct_votes_{b}.npz' if phase in ('direct','product') else HERE/f'mix_orders_{b}.npz')
            for r in g.itertuples():
                name=r.kernel+'_'+r.condition if phase in ('direct','product') else r.condition+'_'+r.method
                ref=old[name+'_unit'] if phase in ('direct','product') else old['average3_scalar']
                path=ids[name]
                assert len(path)==len(np.unique(path))==2000 and sha(path)==r.order_digest
                np.testing.assert_array_equal(path[:100],ref[:100])
                t=raw[raw.bank.eq(b)&raw.condition.eq(r.condition)]
                t=t[t.kernel.eq(r.kernel)] if phase in ('direct','product') else t[t.method.eq(r.method)]
                assert sorted(t.budget)==list(range(100,2001,100)) and t.annotation_sha256.eq(r.annotation_sha256).all()
                for v in t.itertuples():assert len(np.setdiff1d(path[:v.budget],ref[:v.budget]))==v.changed
                seen+=1
    print('Verified',seen,'pinned orders and',20*seen,'paired observations.')

if __name__=='__main__':
    tiny()
    print('All 84 direct and blended toy paths passed with query checks.')
    histories()
