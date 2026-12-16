"""Independent tiny examples for the pool-only criteria and for both greedy update times."""
import numpy as np
import pandas as pd
from scipy import sparse
from direction import weighted
from pool_radius import agreement_curve,equal_volume,HERE,sha,FIXED,RULES
from radius_confidence import score
from discount_sweep import demand
from immediate import immediate
from direction_density import normalizer

def test_radius():
    rng=np.random.default_rng(416)
    unit=lambda v:v/np.linalg.norm(v,axis=1,keepdims=True)
    x=unit(rng.normal(size=(36,6)))
    z=unit(rng.normal(size=(36,8)))
    d=np.linalg.norm(x[:,None]-x[None,:],axis=2)
    r,a=equal_volume(x,5)
    expected=np.sort(d[np.triu_indices(len(x),1)])[89]
    np.testing.assert_allclose(r,expected)
    np.testing.assert_array_equal(a.toarray(),d<=expected)
    # Six exact copies in each block. Keep all ties at the minimum cutoff.
    r,a=equal_volume(np.repeat(np.eye(3),6,axis=0),3)
    assert r==0 and a.nnz==3*36
    order=rng.permutation(len(x))
    near=d.argsort(1)[:,1:14]
    reference=[]
    for m in (4,8,12):
        same=[]
        for j in range(len(x)):
            owner=min([i for i in order[:m] if j!=i],key=lambda i:d[i,j])
            affinity=max(0,z[j]@z[owner])
            kernel=np.exp(-d[j,owner]**2)
            quality=np.linalg.norm(z[near[owner]].mean(0))**2
            same.append([affinity,affinity*kernel,affinity*quality,kernel])
        reference.append(np.mean(same,0))
    np.testing.assert_allclose(agreement_curve(x,z,order,4,3),np.asarray(reference)[:,0])
    np.testing.assert_allclose(score(x,z,near,order,steps=[4,8,12]),reference)

def test_greedy():
    rng=np.random.default_rng(674)
    for n in (18,32):
        k=rng.integers(0,2,(n,n))*rng.integers(0,8,(n,n))
        k[1]=k[0]
        t=sparse.csr_matrix(k)
        z=rng.normal(size=(n,5))
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        p=z.shape[1]*np.mean((z@z.T)**2,axis=1)
        np.testing.assert_allclose(normalizer(z),p)
        for rule,batch in [('half',4),('double',4),('close',4),('immediate',1),('density',1)]:
            picked=[]
            cover=np.zeros(n,dtype=int)
            for step in range(n):
                if step%batch==0:
                    a=z@z[picked].T
                    mass=(np.maximum(a,0)**4 if rule=='close' else a*a).sum(1)
                    if rule=='density':mass/=p
                    weights=np.rint(100000/(1+mass)**{'half':.5,'double':2}.get(rule,1))
                gains=(k-cover).clip(min=0)@weights
                gains[picked]=-1
                chosen=gains.argmax()
                picked.append(chosen)
                cover=np.maximum(cover,k[chosen])
            actual=immediate(t,z,n,normalizer(z) if rule=='density' else None) if batch==1 else weighted(t,z,rule,[],n,batch,demand)
            np.testing.assert_array_equal(actual,picked)

def test_locks():
    for tag,archive in [('pool_radius','pool_radius'),('mix','mix_orders'),('discount','discount_orders'),('immediate','immediate_orders'),('moved','moved_orders'),('density','density_orders')]:
        lock=pd.read_csv(HERE/f'{tag}_lock.csv')
        assert not lock.duplicated(['bank','geometry','method']).any()
        for b in FIXED:
            with np.load(HERE/f'{archive}_{b}.npz') as orders:
                part=lock[lock.bank.eq(b)]
                assert len(part)==len(orders.files)
                for row in part.itertuples():
                    ids=orders[row.geometry+'_'+row.method]
                    assert sha(ids)==row.digest and len(ids)==len(set(ids))==2000
                    assert ids.min()>=0 and ids.max()<(57847 if b=='imagenet50' else 45000)
        assert set(lock.method)==set(RULES)

if __name__=='__main__':
    test_radius()
    test_greedy()
    test_locks()
    print('Radius cutoffs, training-only scores, greedy refresh schedules and all order digests passed.')
