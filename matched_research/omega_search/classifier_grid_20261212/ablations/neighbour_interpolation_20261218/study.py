"""Frozen-prefix Local/Global interpolation. This entry point never selects a model on test."""
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import OLD, checked, read, arr, save, get, digest
from design import (HOME, ALL, ORIGINAL, BANKS, CASES, BUDGETS, LOCALS, GRID, BETAS,
                    GLOBAL, RHO, PIN, ARCHIVE)

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
DEV='cuda' if torch.cuda.is_available() else 'cpu'


def unit(x):
    return F.normalize(x,dim=-1)


def tensor(x):
    return torch.as_tensor(x,device=DEV)


def geometry(z,near=None):
    d=z if near is None else z-F.embedding_bag(near,z,mode='mean')
    d=d.double()
    d-=d.mean(0)
    cov=d.T@d/len(d)
    eig,axes=torch.linalg.eigh((cov+cov.T)*.5)
    return eig.clamp(min=eig.mean()*1e-6),axes


def transform(centered,ev,lam,alpha):
    e,v=ev
    w=(v*((1-lam)*e+lam*e.mean()).pow(-alpha))@v.T
    return unit(centered@w.float())


def neighbors(x):
    chunks=[]
    for i in range(0,len(x),512):
        block=x[i:i+512]@x.T
        block[:,i:i+len(block)].fill_diagonal_(-torch.inf)
        chunks.append(block.topk(100,dim=1,sorted=True).indices)
    return torch.cat(chunks)


def means(x,y,C):
    # Every increment uses its own 100 labels. cumsum makes disjoint batches nested.
    hot=F.one_hot(y,C).float().reshape(len(y),20,100,C)
    total=(hot.transpose(-1,-2)@x.reshape(1,20,100,-1)).cumsum(1)
    return unit(total),hot.sum(2).cumsum(1)>0


def scores(q,u):
    # Keep class as the last axis for the reduction.
    return (q@u.flatten(0,2).T).view(len(q),*u.shape[:3])


def count(s,mask,truth):
    top=s.masked_fill(~mask.unsqueeze(0),-torch.inf).argmax(-1)
    return (top==truth[:,None,None]).sum(0,dtype=torch.int32).short().cpu().numpy()


def adjusted(z,proto):
    # Woodbury identity for (I + rho*p*D_c)^(-1) u_c, without renormalizing the result.
    n,p=z.shape
    if n==1:return np.broadcast_to(proto,(len(RHO),p))
    r=z-z.mean(0)
    gram=(r@r.T).astype(np.float64)
    rhs=(r@proto).astype(np.float64)
    regularizer=n/(p*np.asarray(RHO))
    systems=gram+regularizer[:,None,None]*np.eye(n)
    coeff=np.linalg.solve(systems,np.broadcast_to(rhs,(len(RHO),n))[...,None])[...,0]
    return proto-coeff.astype(z.dtype)@r


def class_scores(x,q,u,y):
    examples=x.cpu().numpy()
    labels=y.cpu().numpy()
    prototypes=u.cpu().numpy()
    weights=np.zeros((len(RHO),*prototypes.shape),dtype=examples.dtype)
    for t,ys in enumerate(labels):
        for j,budget in enumerate(BUDGETS):
            ix=ys[:budget].argsort(kind='stable')
            ends=np.bincount(ys[:budget],minlength=u.shape[2]).cumsum()
            start=0
            for c,end in enumerate(ends):
                if end>start:
                    weights[:,t,j,c]=adjusted(examples[ix[start:end]],prototypes[t,j,c])
                start=end
            assert start==budget
    assert np.isfinite(weights).all()
    return [scores(q,tensor(w)) for w in weights]


def blend(low,high,beta,C):
    budget=torch.as_tensor(BUDGETS,device=low.device,dtype=low.dtype)
    r=(budget/(budget+beta*C))[None,None,:,None]
    return low*(1-r)+high*r


def load(bank,folder,metadata_only=False):
    draw=0 if folder=='validation' else int(folder[-1])
    m,el=checked(bank)
    if bank!='imagenet50':
        assert m['annotations']['cifar100n'][1]==m['human_hash']
    assert digest(m['train'])==m['raw_hash']
    x=np.load(m['train'],mmap_mode='r',allow_pickle=False)
    val=np.load(Path(m['source'])/'inputs'/('validation.npy' if bank=='imagenet50' else 'partitions/validation_indices.npy'))
    np.testing.assert_array_equal(np.sort(np.r_[val,el]),np.arange(len(x)))
    if folder=='validation':
        query=val if metadata_only else x[val]
        truth=arr(*m['annotations']['clean'])[val]
    else:
        from lock import choose
        assert read(HOME/'locked.json')==choose()
        view=Path(m['view'])
        query=arr(view/'test_features.npy',m['test_features_sha256'])
        truth=arr(view/'test_targets.npy',m['test_targets_sha256'])
    cases=list(CASES[:-1] if bank=='imagenet50' else CASES)
    assert cases==m['cases']
    ref=arr(OLD/(bank+'.npz'),m['input_hash'])
    near=ref['near']
    assert hashlib.sha256(near.tobytes()).hexdigest()==m['neighbor_hash']
    assert near.shape==(len(el),13) and near.min()>=0 and near.max()<len(el)
    assert not (near==np.arange(len(el))[:,None]).any()
    full=np.stack([*[np.random.default_rng(j+10*draw).permutation(len(el))[:10000] for j in range(10)],
                   get(bank,'maxherding'),get(bank,'probcover')]).astype(np.int64)
    order_sha=hashlib.sha256(full.tobytes()).hexdigest()
    with (HOME/'order_pins.csv').open() as f:
        assert [r['order_sha256'] for r in csv.DictReader(f) if r['bank']==bank and int(r['draw'])==draw]==[order_sha]
    ids=full[:,:2000]
    np.testing.assert_array_equal(ids[10 if draw else 0:],ref['orders'][10 if draw else 0:])
    noise=read(OLD/'repeats.json')[bank][str(draw)] if draw else {}
    assert not draw or set(noise)==set(cases[1:5])
    annotations=np.stack([arr(*noise.get(c,m['annotations'][c]))[el] for c in cases])
    labels=annotations[:,ids].transpose(1,0,2)
    if metadata_only:return len(el),len(query),labels.shape,order_sha
    order,rev=np.unique(ids.flatten(),return_inverse=True)
    return (unit(tensor(x[el]).float()),unit(tensor(query).float()),tensor(truth).long(),
            tensor(near).long(),tensor(order),tensor(rev.reshape(ids.shape)),tensor(labels).long(),order_sha)


@torch.inference_mode()
def run(bank,folder):
    assert folder in ('validation','test0','test1','test2')
    assert read(HOME/'protocol.json')['pin']==PIN
    target=HOME/'counts'/folder/(bank+'.npz')
    if target.exists():
        from lock import read_scores
        read_scores(folder,bank)
        return
    start=time.monotonic()
    def progress(s):print(bank,folder,s,'seconds',round(time.monotonic()-start,1),flush=True)
    z,q,truth,near,unique,indices,labels,sha=load(bank,folder)
    prior=dict(np.load(HOME/'prior'/folder/(bank+'.npz'),allow_pickle=False))
    assert str(prior.pop('pin'))==PIN
    out={k:v for k,v in prior.items() if k in ARCHIVE}
    C=50 if bank=='imagenet50' else 100
    dcase=[0] if C==50 else [0,5]
    centered=torch.cat((z[unique],q))-z.double().mean(0).float()
    def split(mat,i):
        return mat[indices[i]],mat[len(unique):]
    def record(k,i,s,mask):
        if k not in out:out[k]=np.empty((12,len(mask),20),np.int16)
        out[k][i]=count(s,mask,truth)
    progress('inputs verified')
    closest=neighbors(z)
    ev={0:geometry(z),13:geometry(z,near)}
    for k in (25,50,75,100):
        ev[k]=geometry(z,closest[:,:k].contiguous())
    progress('training geometries ready')
    del closest,z
    for k,lam,a in GRID:
        name=f'local{k}_l{lam:g}_a{a:g}'
        if name in out or (k,lam,a) in LOCALS:continue
        mat=transform(centered,ev[k],lam,a)
        for i in range(12):
            x,v=split(mat,i)
            u,mask=means(x,labels[i],C)
            record(name,i,scores(v,u),mask)
        del mat
    progress('B complete except common anchors')
    banks={k:transform(centered,ev[k],lam,a) for k,lam,a in LOCALS}
    banks.update({g:transform(centered,ev[0],0,g) for g in GLOBAL})
    banks['local13']=transform(centered,ev[13],0,.25)
    banks['global']=transform(centered,ev[0],0,.25)
    del ev,centered
    for i,y in enumerate(labels):
        global_scores={}
        for k in ['local13','global',*GLOBAL]:
            x,v=split(banks[k],i)
            u,mask=means(x,y,C)
            s=scores(v,u)
            if isinstance(k,str):record(k,i,s,mask)
            else:global_scores[k]=s
            if k==.4:
                record('global04',i,s,mask)
                adjusted_g=class_scores(x,v,u[dcase],y[dcase])
        for k,lam,a in LOCALS:
            x,v=split(banks[k],i)
            u,mask=means(x,y,C)
            low=scores(v,u)
            record(f'reg{k}',i,low,mask)
            for g,high in global_scores.items():
                for beta in BETAS:
                    name=f'blend{k}_g{g:g}_b{beta}'
                    if name not in prior:record(name,i,blend(low,high,beta,C),mask)
            dm=mask[dcase]
            for j,low_d in enumerate(class_scores(x,v,u[dcase],y[dcase])):
                rho=RHO[j]
                record(f'local{k}_r{rho:g}',i,low_d,dm)
                for beta in (30,60):
                    for side,l,h in [('local',low_d,global_scores[.4][:,dcase]),
                                     ('global',low[:,dcase],adjusted_g[j]),
                                     ('both',low_d,adjusted_g[j])]:
                        record(f'blend{k}_b{beta}_{side}_r{rho:g}',i,blend(l,h,beta,C),dm)
        progress(f'A/C/D selection {i+1}/12')
    out.setdefault('local50_l0.5_a0.75',out['reg50'])
    assert set(out)==set(ALL)|set(ORIGINAL)
    for name,anchor in prior.items():
        if name in ORIGINAL:
            delta=np.abs(anchor.astype('int32')-out[name])
            assert delta.max()<=2,(name,delta.max())
    for k,v in out.items():
        assert v.shape==(12,len(dcase) if ALL.get(k,{}).get('family')=='D' else len(labels[0]),20)
        assert v.min()>=0 and v.max()<=len(truth)
    save(target,**out,pin=PIN,bank=bank,split=folder,den=len(truth),order_sha=sha)
    progress('saved '+str(len(out))+' matched curves')


if __name__=='__main__':
    i=int(sys.argv[1])
    run(BANKS[i%3],'validation' if sys.argv[2]=='validation' else 'test'+str(i//3))
