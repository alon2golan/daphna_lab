"""Frozen covariance and conventional discriminant calculations."""
import numpy as np
from scipy.linalg import eigh,solve


ARMS=('local','global','within_local','within_global','shuffled_local','simple','lda_ledoit_wolf','ridge_rda')
CORE=(100,400,800,1400)
CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')


def trace_unit(cov):
    trace=np.trace(cov)
    if trace<=0:raise ValueError('Covariance has zero trace')
    return (len(cov)/trace)*cov


def within(xs,labels):
    classes,inverse,sizes=np.unique(labels,return_inverse=True,return_counts=True)
    sums=np.zeros((len(classes),xs.shape[1]),dtype=np.float64)
    np.add.at(sums,inverse,xs)
    means=sums/sizes[:,None]
    res=xs-means[inverse]
    nu=len(xs)-len(classes)
    cov=res.T@res
    assert nu==sum(sizes-1)
    return classes,means,res,None if not nu or np.trace(cov)<=0 else trace_unit(cov),nu


def blend(prior,pooled,nu):
    if pooled is None:return prior
    d=len(prior)
    return (d*prior+nu*pooled)/(d+nu)


def unit(a):
    n=np.linalg.norm(a,axis=1,keepdims=True)
    assert (n>0).all()
    return a/n


def fractional(cov,global_cov,mu,xs,ts):
    eig,vec=eigh(cov,driver='evd',check_finite=False)
    weights=np.maximum(eig,eig.mean()*1e-6)**(-.25)
    linear=(vec*weights)@vec.T
    gain=np.sqrt(np.trace(global_cov)/np.sum((vec*(global_cov@vec)).sum(0)*weights**2))
    def apply(x):
        f=(((x-mu)@linear)*gain+mu).astype('float32')
        return unit(f-mu).astype('float32')
    return apply(xs),apply(ts)


def prototypes(x,t,labels,euclidean=False):
    classes,inverse,sizes=np.unique(labels,return_inverse=True,return_counts=True)
    means=np.zeros((len(classes),x.shape[1]));np.add.at(means,inverse,x)
    if euclidean:
        means/=sizes[:,None]
        values=2*t@means.T-np.square(means).sum(1)
    else:values=t@unit(means).T
    return classes[values.argmax(1)]


def ledoit_wolf(residuals):
    # Ledoit–Wolf's identity-target shrinkage; residuals already have mean zero.
    n,d=residuals.shape
    sample=residuals.T@residuals/n
    mu=np.trace(sample)/d
    norm=float(np.sum(sample**2))
    delta=float(np.sum((sample-mu*np.eye(d))**2))
    beta=(np.mean(np.square(np.einsum('ij,ij->i',residuals,residuals)))-norm)/n
    fraction=0. if delta==0 else min(1.,max(0.,beta/delta))
    cov=(1-fraction)*sample
    cov.flat[::d+1]+=fraction*mu
    return cov,fraction


def discriminants(xs,ts,labels):
    classes,means,res,cov,nu=within(xs,labels)
    d=xs.shape[1]
    eye=np.eye(d)
    def predict(s):
        # Positive definite in the screened data. Floor only if a null direction is present.
        try:coef=solve(s,means.T,assume_a='pos',check_finite=False)
        except np.linalg.LinAlgError:
            eig,v=eigh(s,check_finite=False)
            coef=(v*(1/np.maximum(eig,max(1e-12,eig.mean()*1e-6))))@(v.T@means.T)
        score=ts@coef-.5*np.einsum('ij,ji->i',means,coef)
        return classes[score.argmax(1)]
    if cov is None:return predict(eye),predict(eye),1.
    lw,fraction=ledoit_wolf(res)
    return predict(lw),predict(blend(eye,cov,nu)),float(fraction)


def selfcheck():
    x=np.array([[1.,0.],[2.,0.],[0.,1.],[0.,2.]])
    labels=np.array([0,0,1,1]);classes,_,res,q,nu=within(x,labels)
    assert nu==2
    np.testing.assert_allclose(q,np.eye(2));np.testing.assert_allclose(res.sum(0),0)
    a=np.array([[1.3,.1],[.1,.7]])
    assert blend(a,None,0) is a
    np.testing.assert_allclose(blend(a,q,nu),.5*(a+q))
    assert within(x,np.arange(4))[3] is None
    assert within(np.ones((4,2)),labels)[3] is None
    u=unit(np.array([[1.,2.],[.4,2.],[3.,.2],[1.,.1]]))
    mu=u.mean(0);gc=np.cov(u,rowvar=False,bias=True)
    z,test=fractional(a,gc,mu,u,u)
    np.testing.assert_allclose(z,test);np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=2e-7)
    return True
