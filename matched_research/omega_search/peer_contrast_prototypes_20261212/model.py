"""Add same-class pair evidence after subtracting its training-pool background."""
import numpy as np


def unit(x):
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norms,out=np.zeros_like(x),where=norms>0)


def directions(v, labels, mean, covariance):
    classes, inv, sizes=np.unique(labels,return_inverse=True,return_counts=True)
    totals=np.zeros((len(classes),v.shape[1]))
    np.add.at(totals,inv,v)
    x=np.asarray(v,dtype=float)-mean
    r=totals-sizes[:,None]*mean
    agreement=np.einsum("ij,ij->i",x,r[inv]-x)
    peer=np.zeros_like(totals)
    np.add.at(peer,inv,x*agreement[:,None])
    correction=peer-(sizes-1)[:,None]*(r@covariance)
    correction[sizes==1]=0
    peer[sizes==1]=0
    # Eq. 10 uses the cosine of each support with its other class members.
    normed=unit(np.asarray(v,dtype=float))
    totals_norm=np.zeros_like(totals)
    np.add.at(totals_norm,inv,normed)
    cos=np.einsum("ij,ij->i",normed,totals_norm[inv]-normed)
    cos=cos/np.maximum(sizes[inv]-1,1)
    exp=np.exp(cos/.2)
    liang=np.zeros_like(totals)
    np.add.at(liang,inv,v*exp[:,None])
    liang/=np.bincount(inv,weights=exp)[:,None]
    proposed=totals+correction
    zero=np.linalg.norm(proposed,axis=1)==0
    proposed[zero]=totals[zero]
    return classes,dict(anchor=unit(totals),peers=unit(totals+peer),
                        contrast=unit(proposed),liang=unit(liang),liang_euclidean=liang)


def check():
    rng=np.random.default_rng(274)
    pool=unit(rng.normal(size=(40,6)))
    mean=pool.mean(0)
    centered=pool-mean
    covariance=centered.T@centered/len(pool)
    v=pool[:7]
    y=np.array([4,6,4,6,4,9,6])
    cls,rules=directions(v,y,mean,covariance)
    for pos,c in enumerate(cls):
        u=v[y==c];x=u-mean
        cross=sum(((np.outer(i,i)-covariance)@j for a,i in enumerate(x) for b,j in enumerate(x) if a!=b),start=np.zeros(v.shape[1]))
        expected=unit((u.sum(0)+cross)[None])[0]
        np.testing.assert_allclose(rules["contrast"][pos],expected,atol=1e-14,rtol=0)
        a=np.ones(1) if len(u)==1 else np.exp(((u@u.T).sum(1)-1)/((len(u)-1)*.2))
        np.testing.assert_allclose(rules["liang_euclidean"][pos],np.average(u,weights=a,axis=0),atol=1e-14)
    # Exact conditional enumeration of the two independent observed-class draws.
    base=np.array([[-1.,0.],[.4,1.],[.6,-1.]])
    mean=base.mean(0)
    np.testing.assert_allclose(mean,0,atol=1e-14)
    cov=base.T@base/len(base)
    clean=(np.outer(base[0],base[0])-cov)@base[0]
    rate=.4;pr=[1-rate,rate/2,rate/2]
    actual=sum(pr[a]*pr[b]*(np.outer(x,x)-cov)@z for a,x in enumerate(base) for b,z in enumerate(base))
    np.testing.assert_allclose(actual,(1-3*rate/2)**2*clean,atol=1e-14)


if __name__=="__main__":
    check()
