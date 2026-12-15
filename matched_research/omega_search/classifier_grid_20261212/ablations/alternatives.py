"""One-factor changes from the fixed k=13, alpha=.25 local cosine classifier."""
from engine import *
import math

def base(t):
    return eig(covariance(residual(t.z,t.near).double()))

def intrinsic(t):
    z=t.z
    ev=base(t)
    t.proto('raw',z,t.t)
    t.proto('no_center',*t.mapped(ev,center=False))
    x,q=t.mapped(ev,normalize=False)
    # Query scaling cannot change an argmax over normalized prototypes.
    t.proto('no_unit',x,q)
    x,q=t.mapped(ev)
    t.proto('euclidean',x,q,'euclidean')
    t.proto('no_proto_unit',x,q,'mean')
    # Initial norm ablation retains the cosine neighborhood graph.
    evraw=eig(covariance(residual(t.x,t.near).double()))
    t.proto('raw_inputs',*t.mapped(evraw,raw=True))
    d=residual(z,t.near)
    diag=d.double().var(dim=0,correction=0)
    weights=diag.clamp_min(diag.mean()*1e-6).pow(-.25).float()
    t.proto('diag',unit((z-t.mu)*weights),unit((t.t-t.mu)*weights))
    # Random sets sampled uniformly without replacement excluding the anchor.
    rng=np.random.default_rng(1001)
    r=np.stack([rng.choice(len(z)-1,13,replace=False) for _ in range(len(z))])
    r+=r>=np.arange(len(z))[:,None]
    random=torch.as_tensor(r,device=DEV)
    t.proto('randgraph',*t.mapped(eig(covariance(residual(z,random).double()))))
    # Decompose the second moment of all directed point-to-neighbor differences.
    a=z.double()
    b=F.embedding_bag(t.near,a,mode='mean')
    freq=torch.bincount(t.near.flatten(),minlength=len(z))/13.
    cross=a.T@b
    mean=(a-b).mean(0)
    cov=(a.T@a+a.T@(freq[:,None]*a)-cross-cross.T)/len(a)-torch.outer(mean,mean)
    t.proto('pairs',*t.mapped(eig(cov)))

def blend(t):
    loc=covariance(residual(t.z,t.near).double())
    glob=covariance(t.z.double())
    for k in range(1,10):
        a=k/10
        start=sync()
        ev=eig(a*loc/loc.trace()+(1-a)*glob/glob.trace())
        t.proto(f'mix{k}',*t.mapped(ev),start=start)

def shrink(t):
    e,v=eig(covariance(residual(t.z,t.near).double()))
    for l in [.0001,.001,.01,.03,.1,.2,.3,.5,.75,.9]:
        for a in [.25,.5,.75,1.]:
            start=sync()
            t.proto(f'reg{l:g}_a{a:g}',*t.mapped(((1-l)*e+l*e.mean(),v),a),start=start)

def radii(t):
    z=t.z
    rr=[.5,.65,.75,.85,.95,1.]
    res=[torch.empty_like(z) for _ in rr]
    counts=[[] for _ in rr]
    for i in range(0,len(z),1024):
        x=z[i:i+1024]
        sim=x@z.T
        sim[:,i:i+len(x)].fill_diagonal_(-torch.inf)
        for r,arr,stats in zip(rr,res,counts):
            mask=(sim>1-r*r/2).float()
            n=mask.sum(1,keepdim=True)
            stats.append(n)
            avg=(mask@z)/n.clamp_min(1)
            arr[i:i+len(x)]=x-torch.where(n==0,z[t.near[i:i+len(x),0]],avg)
    for r,arr,stats in zip(rr,res,counts):
        start=sync()
        cnt=torch.cat(stats)
        t.log[str(r)]=[float(cnt.mean()),float((cnt==0).float().mean())]
        t.proto(f'radius{r:g}',*t.mapped(eig(covariance(arr.double()))),start=start)

def knn(t,kind):
    start=sync()
    if kind=='local':z,q=t.mapped(base(t))
    elif kind=='global':z,q=t.mapped(eig(covariance(t.z.double())))
    else:z,q=t.z,t.t
    opts=[(1,False),(5,False),(10,False),(5,True),(10,True)]
    out={p:torch.empty((t.S,t.C,20,2),dtype=torch.long,device=DEV) for p in opts}
    for i,ids in enumerate(t.orders):
        sim=q@z[ids].T
        best=sim[:,:0]
        loc=torch.empty_like(best,dtype=torch.long)
        for j,b in enumerate(range(100,2001,100)):
            cand=torch.cat([best,sim[:,b-100:b]],1)
            best,ix=cand.sort(dim=1,descending=True,stable=True)
            best,ix=best[:,:10],ix[:,:10]
            loc=torch.cat([loc,torch.arange(b-100,b,device=DEV)[None,:].expand(len(q),-1)],1).gather(1,ix)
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
            for b in range(100,2001,100):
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
    t.record('kmeans2',torch.stack(result).view(t.S,t.C,20,2),start)

if __name__=='__main__':
    b,ix=sys.argv[1:3]
    t=Trial(b,'alt'+ix)
    i=int(ix)
    if i<4:[intrinsic,blend,shrink,radii][i](t)
    elif i<7:knn(t,['raw','local','global'][i-4])
    else:two(t)
    t.save()
