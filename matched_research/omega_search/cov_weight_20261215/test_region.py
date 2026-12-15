import numpy as np
from region import score,REGION
from pilot import weight, unit
from scipy.sparse import csr_matrix
rng=np.random.default_rng(872)
n=93
near=np.array([rng.choice(np.delete(np.arange(n),i),13,replace=False) for i in range(n)])
current=rng.integers(0,14,n)
current[:13]=np.arange(13)
current[current==13]=0
observed=rng.choice([10,20,30,40],14)
_,owner=np.unique(observed,return_inverse=True)
pred=rng.integers(0,owner.max()+1,n)
covered=rng.random(n)<.4
for m in REGION:
    out=score(m,current,pred,owner,near,covered)
    for j,i in enumerate(current):
        counts=np.bincount(pred[current==i],minlength=owner.max()+1)
        q=counts/counts.sum()
        reg=1-q[owner[i]]
        rival=q.max()-q[owner[i]]
        d=np.mean(pred[near[j]]!=owner[i])
        expected=dict(region=reg,region_joint=reg*d,region_rival=rival,
                      region_fallback=d if rival>0 else 1-int(covered[j]))
        assert abs(out[j]/1e5-expected[m])<=5.0001e-6
x=unit(rng.normal(size=(n,12)))
for m in REGION:
    w=weight('pc_every_'+m,x,near,csr_matrix((n,n)),covered,current,np.arange(14),observed)
    assert w.dtype==np.int64 and w.min()>=0 and w.max()<=100000
print('Matched all region votes by direct enumeration, including empty representative cells.')
from region import top_two
for classes in [1,2,5,10]:
    raw=rng.integers(0,6,(n,classes)).astype(float)
    top=(-raw).argsort(1,kind='stable')
    a=rng.integers(0,classes,n)
    for mode in ('two','two_cover','two_half'):
        val=top_two(mode,raw.copy(),top[:,0],a,near,covered)
        for j in range(n):
            q=sum(a[j] not in top[t,:2] for t in near[j])
            if mode=='two_cover' and not covered[j]:q=13
            if mode=='two_half':q+=sum(a[j]!=top[t,0] for t in near[j])
            assert q==val[j]
print('All first and second choices matched stable class sorting, including ties.')
