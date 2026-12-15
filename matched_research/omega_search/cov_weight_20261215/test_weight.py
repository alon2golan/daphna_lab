"""Independent dense checks for the new acquisition votes and the incremental selector."""
import numpy as np
from scipy.sparse import csr_matrix

from pilot import pick, unit, weight, order


def test_integer_greedy():
    rnd=np.random.default_rng(811)
    for n in [59,87]:
        for _ in range(12):
            full=rnd.random((n,n))<.019
            full=full|full.T|np.eye(n,dtype=bool)
            previous=np.sort(rnd.choice(n,7,replace=False))
            omega=rnd.integers(0,14,n,dtype=np.int64)
            for reopen in (True,False):
                covered=np.zeros(n,dtype=bool)
                if reopen:
                    covered[previous]=True
                else:
                    covered=full[previous].any(0)
                old=covered.copy()
                available=~np.isin(np.arange(n),previous)
                oracle=[]
                for _ in range(9):
                    scores=full@np.where(covered,0,omega)
                    scores[~available]=-1
                    chosen=int(scores.argmax())
                    oracle.append(chosen)
                    available[chosen]=False
                    covered |= full[chosen]
                batch=pick(csr_matrix(full),old,omega,count=len(oracle),forbidden=previous)
                np.testing.assert_array_equal(batch,oracle)
                np.testing.assert_array_equal(old,covered)


def test_disagreement():
    rnd=np.random.default_rng(18)
    z=unit(rnd.normal(size=(91,8)))
    sim=z@z.T
    near=np.argsort(-sim)[:,1:14]
    g=sim>.44
    ids=rnd.choice(len(z),29,replace=False)
    known=rnd.choice([2,5,9],len(ids))
    centers=unit(np.stack([z[ids[known==c]].mean(0) for c in [2,5,9]]))
    prediction=np.array([2,5,9])[(z@centers.T).argmax(1)]
    owner=sim[:,ids].argmax(1)
    n=g[:,ids].sum(1)
    d=np.array([sum(prediction[t]!=known[owner[j]] for t in row) for j,row in enumerate(near)])
    expected={'pc_every_vote':d,'pc_reopen_direct':(n==0)|(prediction!=known[owner]),
              'pc_every_decay':np.rint(100000*d/(n+1)),
              'pc_reopen_decay':np.rint(100000*((n==0)|(prediction!=known[owner])).astype(int)/(n+1))}
    for name,values in expected.items():
        np.testing.assert_array_equal(weight(name,z,near,csr_matrix(g),n>0,owner,ids,known),values)


def test_unused_labels():
    n=2100
    x=unit(np.random.default_rng(5).normal(size=(n,6)).astype('float32'))
    near=(np.arange(n)[:,None]+np.arange(1,14))%n
    g=csr_matrix(np.eye(n,dtype=bool))
    y=np.arange(n)%7
    a=order('pc_every_vote',x,x,near,g,y,np.arange(n))
    y[np.setdiff1d(np.arange(n),a)]=27
    b=order('pc_every_vote',x,x,near,g,y,np.arange(n))
    np.testing.assert_array_equal(a,b)


if __name__=='__main__':
    test_integer_greedy()
    test_disagreement()
    test_unused_labels()
    print('Incremental winners match dense greedy. Prototype votes and unseen-label invariance verified.')
