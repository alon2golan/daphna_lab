"""Class-specific linear maps. No feature-by-feature matrices per class are needed."""
import numpy as np

RHO=np.array([.01,.1,1.],np.float64)

def actions(z,u):
    """Return p*S*u and columns (I+rho*p*S)^(-1) u for centered class samples."""
    n,p=z.shape
    if n==1:
        return np.zeros_like(u),np.broadcast_to(u,(3,p))
    r=z-z.mean(0)
    g=r@u
    scale=p/n
    a=(g@r)*scale
    gram=(r@r.T).astype(np.float64)
    v=g.astype(np.float64)
    ii=np.diag_indices(n)
    coeff=np.empty((3,n))
    for j,rho in enumerate(RHO):
        M=gram.copy()
        M[ii]+=1/(rho*scale)
        coeff[j]=np.linalg.solve(M,v)
    return a, u-coeff.astype(r.dtype)@r

def metric(d,i):
    from experiment import unit,totals,ALL
    x=unit(np.asarray(d.x[d.orders[i]]))
    y=d.y[i]
    sums,cnt,moments=totals(x,y,d.H,True)
    denom=np.maximum(cnt[...,None],1)
    u=unit(sums)
    present=cnt>0
    p=x.shape[1]
    diag=p*np.maximum(moments/denom-np.square(sums/denom),0)
    diag[cnt<2]=0
    del moments,sums,denom
    out={}
    def record(tag,v,q2=None,bias=None):
        out[f'metric_{d.head}_{tag}']=d.scores(v,present,q2,bias)
    record('diagcov',diag*u)
    for rho,t in [(.1,'m'),(1.,'s'),(10.,'b')]:
        w=1/(1+rho*diag)
        wu=w*u
        if rho!=10:record('diag'+t,wu)
        if rho==1:record('diagunit',unit(wu))
        # Equivalent to -1/2 (x-u)' diag(w) (x-u).
        record('dist'+t,wu,w,-.5*(wu*u).sum(-1))
    del w,wu,diag
    cov=np.zeros_like(u)
    inv=np.zeros((3,*u.shape),dtype=u.dtype)
    for j,labels in enumerate(y):
        for h,n in enumerate(ALL):
            sort=labels[:n].argsort(kind='stable')
            batch=x[sort]
            end=np.cumsum(cnt[j,h],dtype=np.int64)
            start=0
            for c in np.flatnonzero(present[j,h]):
                part=batch[start:end[c]]
                cov[j,h,c],inv[:,j,h,c]=actions(part,u[j,h,c])
                start=end[c]
            assert start==n
    # Multiplying every score by p preserves the exact raw-covariance prediction.
    record('cov',cov)
    record('covm',u+.1*cov)
    record('covs',u+cov)
    record('covunit',unit(cov))
    for j in range(3):record('prec'+str(j),inv[j])
    record('precunit',unit(inv[2]))
    return out
