"""Small exhaustive calculations independent of sparse scoring and lazy candidate updates."""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix

from peer_diversity import RULES, PATH, Weight, pair_score, prior, cover, lock
from available import reweight,picker,lock as lock_available
from path_control import freeze


def direct(k,start,factor,z,f,limit):
    chosen=list(start)
    while len(chosen)<limit:
        seen=k[chosen].max(axis=0) if chosen else np.zeros(len(k))
        count=np.zeros(len(k))
        if z is not None:
            for i in chosen:
                count+=((z@z[i])**2+(f@f[i]).astype(float)**2)/2
        w=np.rint(100000*factor/(1+count)).astype(np.int64)
        gain=np.maximum(k-seen,0)@w
        gain[chosen]=-1
        chosen.append(int(gain.argmax()))
    return chosen


def check_math():
    rng=np.random.default_rng(131)
    n=24
    near=np.asarray([rng.choice(np.delete(np.arange(n),i),13,replace=False) for i in range(n)])
    labels=rng.integers(4,size=n)
    z=rng.normal(size=(n,6))
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    f=rng.normal(size=(n,9)).astype('f')
    f/=np.linalg.norm(f,axis=1,keepdims=True)
    q=pair_score(near,z)
    truth=[np.mean([(z[i]@z[j])**2 for i,j in combinations(r,2)]) for r in near]
    np.testing.assert_allclose(q,truth,atol=1.e-12)
    hard=pair_score(near,np.eye(4)[labels])
    for m,fn in [('diverse_pair',lambda i,j:len({labels[i],labels[j]})),
                 ('agree_pair',lambda i,j:1+int(labels[i]==labels[j]))]:
        truth=[np.mean([fn(i,j) for i,j in combinations(r,2)]) for r in near]
        np.testing.assert_allclose(prior(hard,m),truth)
    d=rng.integers(1,12,size=n)
    reach=d+rng.integers(0,8,size=n)
    np.testing.assert_allclose(d*prior(reach/d,'path_ratio'),reach)
    np.testing.assert_allclose(reach*prior(reach/d,'inverse_path'),d)
    k=rng.integers(0,6,size=(n,n),dtype=np.int32)
    np.fill_diagonal(k,20)
    for m in ['unit',*RULES,*PATH]:
        vals=q if m not in PATH else reach/d
        for start in [(),(2,3,8)]:
            for a,b in [(None,None),(z,f)]:
                count=Weight(vals,m,a,b)
                got=cover(csr_matrix(k),z,m,start=start,limit=19,count=count)
                np.testing.assert_array_equal(got,direct(k,start,prior(vals,m),a,b,19))
    # Every candidate initially has the same number of neighbors. The prior must break the tie.
    k=csr_matrix(np.eye(n,dtype=np.int32))
    got=cover(k,z,'agree_pair',limit=1,count=Weight(q,'agree_pair'))
    assert got[0]==q.argmax() and got[0]!=0


def closer_check():
    w=np.array([2,3,7,10,13,8,9])
    sims=np.array([[1,.5,.3,.7,.8,.6,.2],[.5,1,.6,.8,.4,.1,.6],[.3,.6,1,.2,.9,.4,.3],
        [.7,.8,.2,1,.9,.8,.3],[.8,.4,.9,.9,1,.5,.8],[.6,.1,.4,.8,.5,1,.7],[.2,.6,.3,.3,.8,.7,1]])
    adj=sims>=.4
    ids=np.array([0,1])
    threshold=np.where(adj[ids],sims[ids],-np.inf).max(axis=0)
    valid=adj&(sims>threshold[None,:])
    m=valid.sum(axis=0)
    d=adj.sum(axis=0)
    for rule in ['available','equal_total']:
        u=reweight(w,d,m,rule)/100000
        expected=np.array([v*(a/b if rule=='available' else b/a) if a else 0 for v,a,b in zip(w,m,d)])
        np.testing.assert_allclose(u,expected,atol=.000005)
        # Evaluate the greedy batch by enumerating columns from scratch.
        have=valid.copy()
        best=[]
        for _ in range(2):
            gain=have@np.rint(u*100000)
            i=gain.argmax()
            assert gain[i]>0
            best.append(i)
            have[:,have[i].copy()]=False
        import closer
        original=closer.choose
        def small(*args):return original(*args,count=2)
        try:
            closer.choose=small
            got=picker(rule)(csr_matrix(adj),sims[adj],threshold,ids,w,None)
            np.testing.assert_array_equal(got,best)
        finally:closer.choose=original


if __name__=='__main__':
    check_math()
    closer_check()
    for use_path in (False,True):
        for direct_kernel in (False,True):lock(direct_kernel,use_path)
    freeze()
    lock_available()
    print('Exact greedy, rank votes, immutable order hashes and reference replays verified')
