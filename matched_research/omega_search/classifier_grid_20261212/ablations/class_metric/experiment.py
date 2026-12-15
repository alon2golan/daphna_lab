"""Frozen-classifier experiment. Stream blocks of query scores, retaining only correct counts."""
from pathlib import Path
import sys, time, json, hashlib, os
import numpy as np
import torch
from schema import BASE,NORM,METRIC
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'long_grid'))
from verify_input import validated,local
from assemble import ROOT,BANKS,ALL,UI,get,arr,read,save
from replay_long import apply

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-20)

def prepare(b):
    # The bank loader checks the entire clean label order and pinned CIFAR-100N vector before projection.
    m=read(ROOT.parent/f'{b}.json')
    x,_,_,el,annotations,test,truth=validated(b)
    full=arr(local(Path(m['train'])),m['raw_hash'])
    np.testing.assert_array_equal(x,full[el])
    val=np.setdiff1d(np.arange(len(full)),el)
    clean=arr(local(Path(m['annotations']['clean'][0])),m['annotations']['clean'][1])
    target=np.r_[clean[val],truth]
    base=arr(ROOT.parent/f'{b}.npz',m['input_hash'])
    neighbors=base['near']
    assert hashlib.sha256(neighbors.tobytes()).hexdigest()==m['neighbor_hash']
    orders=np.stack([*[np.random.default_rng(i).permutation(len(el))[:10000] for i in range(10)],
                     get(b,'maxherding'),get(b,'probcover')])
    np.testing.assert_array_equal(orders[:,:2000],base['orders'])
    sha=hashlib.sha256(orders.astype(np.int64).tobytes()).hexdigest()
    assert sha in (ROOT/'input_checks.csv').read_text()
    y=np.stack([annotations[c] for c in m['cases']])[:,orders].transpose(1,0,2)
    with np.load(UI/'neighbour_extended.npz',allow_pickle=False) as z:
        assert z[b+'_den'].tolist()==[len(val),len(truth)]
    d=HOME/'cache'/b
    d.mkdir(parents=True,exist_ok=True)
    np.savez(d/'common.npz',target=target,nval=len(val),orders=orders,labels=y,classes=50 if b=='imagenet50' else 100,order_sha=sha)
    for inp in ('unit','raw'):
        z=unit(x) if inp=='unit' else x
        qt=np.r_[full[val],test]
        q=unit(qt) if inp=='unit' else qt
        mu=z.mean(0,dtype=np.float64).astype('float32')
        for head in ('L','G'):
            start=time.monotonic()
            residual=z.copy()
            if head=='L':
                for j in range(0,len(z),256):
                    residual[j:j+256]-=z[neighbors[j:j+256]].mean(1)
            w=apply(residual.astype('float64'),.25,0.).astype('float32')
            for split,features in [('x',z),('q',q)]:
                mat=(features-mu)@w
                assert np.isfinite(mat).all()
                np.save(d/f'{head}_{inp}_{split}.npy',mat)
            print('Prepared',b,head,inp,round(time.monotonic()-start,1),flush=True)

class Data:
    def __init__(self,b,head,inp):
        self.bank=b
        self.head=head
        self.inp=inp
        d=HOME/'cache'/b
        common=dict(np.load(d/'common.npz'))
        self.orders=common['orders']
        self.y=common['labels']
        self.H=int(common['classes'])
        self.nv=int(common['nval'])
        self.target=common['target']
        self.x=np.load(d/f'{head}_{inp}_x.npy',mmap_mode='r')
        self.q=np.load(d/f'{head}_{inp}_q.npy',mmap_mode='r')
        self.order_sha=common['order_sha'].item()
        self.device=os.getenv('METRIC_DEVICE','mps' if torch.backends.mps.is_available() else 'cpu')
        self.query=torch.as_tensor(unit(self.q),device=self.device)
        self.truth=torch.as_tensor(self.target.astype('int64'),device=self.device)
        self.verified=False

    def scores(self,means,present,squared=None,bias=None):
        # means and present are (case, budget, class, [feature]). One positive
        # scale per query cannot affect any linear rule, even after class weighting.
        result=[]
        feats=self.query.shape[1]
        flat=means.reshape(-1,self.H,feats)
        active=present.reshape(-1,self.H)
        for i in range(0,len(flat),36):
            weights=torch.as_tensor(flat[i:i+36].reshape(-1,feats),device=self.device)
            s=self.query@weights.T
            if squared is not None:
                p=torch.as_tensor(squared.reshape(flat.shape)[i:i+36].reshape(-1,feats),device=self.device)
                s.addmm_(self.query.square(),p.T,alpha=-.5)
                s.add_(torch.as_tensor(bias.reshape(-1,self.H)[i:i+36].reshape(-1),device=self.device))
            s=s.view(len(self.target),-1,self.H)
            s.masked_fill_(~torch.as_tensor(active[i:i+36],device=self.device),-torch.inf)
            cls=s.argmax(-1)
            if not self.verified and squared is None:
                # Test dropping only the query norm on every query, allowing float32 near ties.
                raw=self.q@flat[0].T
                raw[:,~active[0]]=-np.inf
                alt=raw.argmax(1)
                assert np.all(np.abs(raw[np.arange(len(raw)),alt]-raw[np.arange(len(raw)),cls[:,0].cpu().numpy()])<1.e-3)
                self.verified=True
            ok=cls==self.truth[:,None]
            r=torch.stack([ok[:self.nv].sum(0,dtype=torch.int32),ok[self.nv:].sum(0,dtype=torch.int32)],1)
            result.append(r.cpu().numpy())
        return np.concatenate(result).reshape(*present.shape[:2],2).astype('int16')

def totals(x,y,H,squares=False):
    c,n=y.shape
    cuts=np.r_[0,ALL]
    # Sum each incremental batch exactly once, then recover all nested prefixes.
    hot=np.eye(H,dtype='float32')[y]
    sums=np.empty((c,len(ALL),H,x.shape[-1]),'float32')
    counts=np.empty((c,len(ALL),H),'float32')
    if squares: moments=np.empty_like(sums)
    for j,(l,r) in enumerate(zip(cuts,cuts[1:])):
        h=hot[:,l:r].swapaxes(-2,-1).copy()
        counts[:,j]=h.sum(-1)
        h=h.reshape(-1,r-l)
        sums[:,j]=(h@x[l:r]).reshape(c,H,-1)
        if squares:moments[:,j]=(h@np.square(x[l:r])).reshape(c,H,-1)
    sums=np.cumsum(sums,1,out=sums)
    counts=np.cumsum(counts,1,out=counts)
    if squares:return sums,counts,np.cumsum(moments,1,out=moments)
    return sums,counts

def normalization(d,i):
    out={}
    x=d.x[d.orders[i]]
    for train,z in [('unit',unit(x)),('raw',x)]:
        sums,cnt=totals(z,d.y[i],d.H)
        for proto,values in [('unit',unit(sums)),('mean',sums/np.maximum(cnt[...,None],1)),('sum',sums)]:
            key=f'nrm_{d.head}_{d.inp}_{train}_{proto}'
            out[key]=d.scores(values,cnt>0)
    return out

def run(bank,kind):
    for head in ('L','G'):
        for inp in (('unit','raw') if kind=='norm' else ('unit',)):
            d=Data(bank,head,inp)
            if kind=='norm':fn=normalization
            else:
                from class_rules import metric
                fn=metric
            for i in [10,11,*range(10)]:
                path=HOME/'counts'/bank/f'{kind}_{head}_{inp}_{i}.npz'
                if path.exists():continue
                t=time.monotonic()
                out=fn(d,i)
                assert set(out)<=(NORM if kind=='norm' else METRIC).keys()
                save(path,**out,order_sha=d.order_sha)
                print('Saved',path.name,bank,len(out),d.device,round(time.monotonic()-t,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    kind=sys.argv[1]
    for b in sys.argv[2:] or BANKS:
        if kind in ('prepare','first'):prepare(b)
        if kind!='prepare':run(b,'norm' if kind=='first' else kind)
