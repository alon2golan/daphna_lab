from engine import *

def base(t):
    return eig(covariance(residual(t.z,t.near).double()))

def knn(t,kind):
    start=sync()
    if kind=='local':z,q=t.mapped(base(t))
    elif kind=='global':z,q=t.mapped(eig(covariance(t.z.double())))
    else:z,q=t.z,t.t
    opts=[(1,False),(5,False),(10,False),(5,True),(10,True)]
    out={p:torch.empty((t.S,t.C,t.B,2),dtype=torch.long,device=DEV) for p in opts}
    for i,ids in enumerate(t.orders):
        sim=q@z[ids].T
        best=sim[:,:0]
        loc=torch.empty_like(best,dtype=torch.long)
        for j,b in enumerate(t.budgets):
            left=t.budgets[j-1] if j else 0
            cand=torch.cat([best,sim[:,left:b]],1)
            best,ix=cand.sort(dim=1,descending=True,stable=True)
            best,ix=best[:,:10],ix[:,:10]
            loc=torch.cat([loc,torch.arange(left,b,device=DEV)[None,:].expand(len(q),-1)],1).gather(1,ix)
            labels=t.labels[i][:,loc]
            same=labels[:,:,:,None]==labels[:,:,None,:]
            weights=(2-2*best).clamp_min(1.e-12).rsqrt()
            for k,weighted in opts:
                if k==1:p=labels[:,:,0]
                else:
                    a=same[:,:,:k,:k].float()
                    if weighted:a=a*weights[None,:,None,:k]
                    winner=a.sum(-1).argmax(-1,keepdim=True)
                    p=labels.gather(2,winner).squeeze(2)
                out[k,weighted][i,:,j]=t.counts(p)
    for (k,w),arr in out.items():
        t.record(f'{kind}_{"w" if w else ""}nn{k}',arr,start)

def two(t):
    """Two Lloyd centroids per represented class. Singletons get one."""
    start=sync()
    z,q=t.mapped(base(t))
    result=[]
    for i,ids in enumerate(t.orders):
        x=z[ids]
        for c,y in enumerate(t.labels[i]):
            for b in t.budgets:
                one=t.onehot[i,c,:b]
                # First point, then farthest point in each class. Empty clusters are ignored.
                a=x[one.argmax(0)]
                s=(x[:b]*a[y[:b]]).sum(1)
                other=x[((2-s[:,None])*one).argmax(0)]
                for _ in range(10):
                    d=(x[:b]-a[y[:b]]).square().sum(1) <= (x[:b]-other[y[:b]]).square().sum(1)
                    mask=torch.cat((one*d[:,None],one*(~d)[:,None]),1)
                    cnt=mask.sum(0)
                    m=(mask.T@x[:b])/cnt.clamp_min(1)[:,None]
                    a,other=m.chunk(2)
                score=(q@unit(m).T).masked_fill_(cnt==0,-torch.inf)
                result.append(t.counts(score.argmax(1)%t.H))
    t.record('kmeans2',torch.stack(result).view(t.S,t.C,t.B,2),start)
