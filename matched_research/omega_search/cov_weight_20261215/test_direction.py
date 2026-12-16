"""Direct enumeration for the weighted coverage selectors, including ties and empty rows."""
import numpy as np
from scipy.sparse import csr_matrix
from direction import weighted,demand,leverage,pilot,kernels
from direction_local import target
from size_study import support,transition

def naive(k,z,rule,first,n,batch):
    a=k.toarray().astype(np.int64)
    out=list(first)
    best=a[first].max(0)
    while len(out)<n:
        ids=np.asarray(out,int)
        gram=z[ids].T@z[ids]
        if rule=='scalar':
            score=1/(1+((z@z[ids].T)**2).sum(1))
        else:
            base=np.eye(z.shape[1])+gram
            score=np.array([np.linalg.det(base+np.outer(t,t))/np.linalg.det(base)-1 for t in z])
            if rule=='reverse':score=2-score
        w=np.rint(1e5*score).astype(np.int64)
        for _ in range(min(n-len(out),batch)):
            gain=np.maximum(0,a-best)@w
            gain[out]=-1
            out.append(gain.argmax())
            best=np.maximum(best,a[out[-1]])
    return np.array(out)

def test():
    rng=np.random.default_rng(11)
    for trial in range(15):
        n=19
        f=pilot.unit(rng.normal(size=(n,5)))
        g=csr_matrix((f@f.T)>.25)
        near=np.argsort(-(f@f.T),axis=1)[:,1:5]
        p=transition(support(near,False))
        local=target(g,p)
        ids=np.arange(3)
        u=g.toarray()[ids].sum(0)
        den=p.toarray().sum(0)
        np.testing.assert_allclose(local(None,ids,'local_count'),1/(1+u))
        np.testing.assert_allclose(local(None,ids,'local_total'),1/(1+u@p.toarray()))
        np.testing.assert_allclose(local(None,ids,'local_average'),1/(1+(u@p.toarray())/den))
        for rule in ['ridge','scalar','reverse']:
            for name,k in kernels(g,near,f):
                first=np.array([1,3,5])
                got=weighted(k,f,rule,first,limit=n,batch=4)
                np.testing.assert_array_equal(naive(k,f,rule,first,n,4),got)
            empty=csr_matrix((n,n),dtype=np.int32)
            np.testing.assert_array_equal(weighted(empty,f,rule,np.array([0]),limit=n,batch=4),np.arange(n))
        assert np.all(leverage(f,ids)+1e-10>=demand(f,ids,'scalar'))
    # A target sharing a direction with two selected points has one third of its original weight.
    z=np.array([[1.,0.],[1.,0.],[0.,1.]])
    for m in ['scalar','ridge']:np.testing.assert_allclose(demand(z,np.array([0,1]),m),[1/3,1/3,1])
    print('Verified 135 greedy orders, determinant ratios, direct coverage counts, ties and empty ballots.')

if __name__=='__main__':test()
