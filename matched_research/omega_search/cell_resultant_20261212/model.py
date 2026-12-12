"""Assign each labeled image one vote split between its own and its cell's directions."""
import numpy as np
from scipy import sparse


def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def refined_support(train,ids,owner):
    ids=np.asarray(ids)
    n=len(train)
    assignment=sparse.csr_matrix((np.ones(n),(owner,np.arange(n))),shape=(len(ids),n))
    counts=np.asarray(assignment.sum(1)).ravel()
    anchor=train[ids].astype(float)
    mean=np.divide(assignment@train,counts[:,None],out=np.zeros_like(anchor),where=counts[:,None]>0)
    length=np.linalg.norm(mean,axis=1)
    if length.max()>1.00001: raise ValueError("Classifier input must have unit feature norms")
    length=np.minimum(length,1.)
    direction=unit(mean)
    direction[length<1e-12]=anchor[length<1e-12]
    residual=(1-length)[:,None]
    return {"anchor":anchor,"cell":direction,"half":.5*(direction+anchor),
            "resultant":mean+residual*anchor},counts,length


def predict(test,ids,observed,euclidean):
    classes,inv=np.unique(observed,return_inverse=True)
    sums=np.zeros((len(classes),ids.shape[1]),dtype=np.float64)
    np.add.at(sums,inv,ids)
    if euclidean:
        m=sums/np.bincount(inv)[:,None]
        scores=2*(test@m.T)-np.einsum("ij,ij->i",m,m)
    else:
        scores=test@unit(sums).T
    return classes[scores.argmax(1)]


def check():
    x=unit(np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.],[1.,1.],[-1.,1.]]))
    ids=np.array([0,1,4,5]);owner=np.array([0,0,2,2,0,0])
    supports,counts,r=refined_support(x,ids,owner)
    for i in range(len(ids)):
        cell=x[owner==i]
        if not len(cell):
            np.testing.assert_allclose(supports["resultant"][i],x[ids[i]])
            continue
        mean=cell.mean(0);length=np.linalg.norm(mean)
        np.testing.assert_allclose(r[i],length)
        np.testing.assert_allclose(supports["resultant"][i],mean+(1-length)*x[ids[i]])
        if length:
            np.testing.assert_allclose(1-length,.5*((cell-mean/length)**2).sum(1).mean())
    assert counts.sum()==len(x)
    orthogonal=np.array([[1.,0.],[-1.,0.]])
    a,_,_=refined_support(orthogonal,[0],[0,0])
    for v in a.values(): np.testing.assert_allclose(v,orthogonal[:1])


if __name__=="__main__":
    check()
