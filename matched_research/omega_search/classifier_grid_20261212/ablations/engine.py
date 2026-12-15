"""Batch evaluation of a metric on exactly the same observed labels. No test-time fitting."""
from pathlib import Path
import json, sys, os, time, hashlib
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
BANKS=['byol','simclr','imagenet50']
KS=[13,1,2,3,5,7,10,20,30,50,100,200,500,1000]
ALPHAS=[-.25,0,.05,.1,.15,.2,.25,.3,.4,.5,.6,.75,1.]
DEV='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','3')))
unit=lambda x:F.normalize(x,dim=-1)

def check(f,pin):
    with open(f,'rb') as s:
        h=hashlib.sha256()
        for part in iter(lambda:s.read(1<<22),b''):h.update(part)
    assert h.hexdigest()==pin,f

def sync():
    if DEV=='cuda':torch.cuda.synchronize()
    return time.perf_counter()

def covariance(d):
    centered=(d-d.mean(0))
    return centered.T@centered/len(d)

def eig(c):
    # The tiny eigenvalues of labeled-only estimates need double precision.
    e,v=torch.linalg.eigh(((c+c.T)*.5).double())
    e=e.clamp_min(e.mean().clamp_min(1.e-20)*1e-6)
    return e,v

def power(ev,a):
    e,v=ev
    return ((v*e.pow(-a))@v.T).float()

def neighbors(z,k):
    best=[]
    for i in range(0,len(z),1024):
        s=z[i:i+1024]@z.T
        s[:,i:i+len(s)].fill_diagonal_(-torch.inf)
        best.append(s.topk(k,dim=1,sorted=True).indices)
    return torch.cat(best)

def residual(z,n):
    return z-F.embedding_bag(n,z,mode='mean')

class Trial:
    def __init__(self,bank,job):
        self.start=sync()
        self.bank=bank
        self.job=job
        m=json.loads((HERE/f'{bank}.json').read_text())
        source=Path(m['source'])/'inputs'
        view=Path(m['view'])
        path=Path(m['train'])
        def arr(f,pin):
            check(f,pin)
            return np.load(f,allow_pickle=False)
        raw=arr(path,m['raw_hash'])
        clean=np.load(path.with_name('train_targets.npy'))
        cases=m['cases']
        ann={c:arr(*m['annotations'][c]) for c in cases}
        np.testing.assert_array_equal(clean,ann['clean'])
        if bank!='imagenet50':
            np.testing.assert_array_equal(clean,np.load(m['human_clean']))
            assert len(clean)==50000 and m['annotations']['cifar100n'][1]==m['human_hash']
        elig=arr(source/'eligible.npy',m['eligible_sha256'])
        val=np.load(source/('validation.npy' if bank=='imagenet50' else 'partitions/validation_indices.npy'))
        np.testing.assert_array_equal(np.sort(np.r_[elig,val]),np.arange(len(clean)))
        test=arr(view/'test_features.npy',m['test_features_sha256'])
        truth=arr(view/'test_targets.npy',m['test_targets_sha256'])
        check(HERE/f'{bank}.npz',m['input_hash'])
        idx=np.load(HERE/f'{bank}.npz')
        assert hashlib.sha256(idx['near'].tobytes()).hexdigest()==m['neighbor_hash']
        self.nv=len(val)
        self.x=torch.as_tensor(raw[elig],device=DEV,dtype=torch.float32)
        self.q=torch.as_tensor(np.concatenate([raw[val],test]),device=DEV,dtype=torch.float32)
        self.truth=torch.as_tensor(np.r_[clean[val],truth],device=DEV,dtype=torch.long)
        self.z,self.t=unit(self.x),unit(self.q)
        self.mu=self.z.double().mean(0).float()
        self.S,self.C,self.H=12,len(cases),100 if bank!='imagenet50' else 50
        self.orders=torch.as_tensor(idx['orders'],device=DEV,dtype=torch.long)
        self.near=torch.as_tensor(idx['near'],device=DEV,dtype=torch.long)
        self.labels=torch.as_tensor(np.stack([ann[c][elig][idx['orders']] for c in cases],1),device=DEV,dtype=torch.long)
        self.onehot=F.one_hot(self.labels,self.H).float()
        self.scores={}
        self.times={}
        self.log={}
        self.ready=sync()
        print(bank,job,DEV,'setup',round(self.ready-self.start,2),flush=True)

    def record(self,name,correct,start):
        assert correct.shape==(self.S,self.C,20,2),correct.shape
        self.scores[name]=correct.cpu().numpy().astype('int16')
        self.times[name]=round(sync()-start,5)

    def counts(self,p):
        ok=p==self.truth
        return torch.stack((ok[...,:self.nv].sum(-1),ok[...,self.nv:].sum(-1)),dim=-1)

    def predict(self,q,means,cnt,rule='cosine'):
        means=means.reshape(-1,self.H,q.shape[-1])
        cnt=cnt.reshape(-1,self.H,1)
        if rule=='cosine':means=unit(means)
        else:means=means/cnt.clamp_min(1)
        blocks=[]
        for a in range(0,len(means),24):
            m=means[a:a+24]
            # Multiply all class means at once. Exclude all unrepresented classes.
            scores=(m.flatten(0,1)@q.T).reshape(len(m),self.H,-1)
            if rule=='euclidean':scores-=.5*m.square().sum(-1,keepdim=True)
            scores.masked_fill_(cnt[a:a+24]==0,-torch.inf)
            blocks.append(self.counts(scores.argmax(1)))
        return torch.cat(blocks)

    def proto(self,name,z,t,rule='cosine',start=None):
        if start is None:start=sync()
        pieces=[]
        for i in range(0,self.S,2):
            x=z[self.orders[i:i+2]].reshape(2,1,20,100,-1)
            hot=self.onehot[i:i+2].reshape(2,self.C,20,100,self.H)
            m=(hot.transpose(-1,-2)@x).cumsum(2)
            n=hot.sum(-2).cumsum(2).unsqueeze(-1)
            pieces.append(self.predict(t,m,n,rule))
        self.record(name,torch.cat(pieces).view(self.S,self.C,20,2),start)

    def mapped(self,ev,a=.25,center=True,normalize=True,raw=False):
        z,t=(self.x,self.q) if raw else (self.z,self.t)
        mu=z.mean(0) if raw else self.mu
        x,q=(z-mu,t-mu) if center else (z,t)
        if a!=0:
            w=power(ev,a)
            x,q=x@w,q@w
        return (unit(x),unit(q)) if normalize else (x,q)

    def sweep(self,k):
        start=sync()
        if k==0:
            d=self.z
        else:
            n=self.near if k==13 else neighbors(self.z,k)
            d=residual(self.z,n)
        ev=eig(covariance(d.double()))
        self.log['geometry_s']=sync()-start
        for a in ALPHAS:
            if a==0 and k!=0:continue
            name=f'k{k}_a{a:g}'
            start=sync()
            self.proto(name,*self.mapped(ev,a),start=start)
            print(name,self.times[name],flush=True)

    def save(self):
        self.log.update(seconds=sync()-self.start,device=torch.cuda.get_device_name() if DEV=='cuda' else 'cpu',
                        validation=self.nv,test=len(self.truth)-self.nv,times=self.times)
        out=HERE/'results'/self.bank
        out.mkdir(exist_ok=True,parents=True)
        path=out/(self.job+'.npz')
        np.savez_compressed(path.with_suffix('.tmp.npz'),**self.scores,info=json.dumps(self.log))
        path.with_suffix('.tmp.npz').replace(path)
        print('finished',path,self.log['seconds'],flush=True)

if __name__=='__main__':
    bank,k=sys.argv[1:3]
    t=Trial(bank,'sweep'+k)
    t.sweep(int(k))
    t.save()
