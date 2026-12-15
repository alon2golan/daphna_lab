"""First-hit disagreement as the only changed ProbCover weight."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from spread import bank_graph,HERE,RADII

def transition(near):
    from scipy.sparse import csr_matrix
    n,k=near.shape
    return csr_matrix((np.full(near.size,1./k,np.float32),near.ravel(),np.arange(n+1)*k),shape=(n,n))

def first_hit(t,selected,labels,steps):
    p=np.zeros((t.shape[0],labels.max()+1),np.float32)
    p[selected,labels]=1.
    for _ in range(steps):
        p=t @ p
        p[selected]=0
        p[selected,labels]=1.
    return p

def weight(p,current,name):
    m=p.sum(1)
    same=p[np.arange(len(m)),current]
    top=m if name=='walk' else p.max(1)
    w=np.divide(top-same,m,out=np.ones_like(m),where=m>0)
    return np.rint(100000*w).astype(np.int64)

def select(name,x,g,t,y,parent):
    import pilot
    history=parent[:100].copy()
    covered=np.zeros(len(x),bool)
    current=np.zeros(len(x),int)
    best=np.full(len(x),-np.inf)
    for b in range(100,2000,100):
        last=history[-100:]
        covered[g[last].indices]=True
        sim=x@x[last].T
        k=sim.argmax(1)
        v=sim[np.arange(len(x)),k]
        current=np.where(v>best,last[k],current)
        best=np.maximum(v,best)
        _,idx=np.unique(y[history],return_inverse=True)
        p=first_hit(t,history,idx,13)
        c=np.searchsorted(np.unique(y[history]),y[current])
        omega=weight(p,c,name)
        batch=pilot.pick(g,covered,omega)
        history=np.r_[history,batch]
    assert len(np.unique(history))==2000
    return history

def run(bank):
    import pilot
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    parent=np.load(HERE/f'spread_{bank}.npz')['plain']
    np.testing.assert_array_equal(parent,pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000))
    full=np.load(pilot.local(pilot.CASE[bank][1]),mmap_mode='r')
    val=np.setdiff1d(np.arange(len(full)),eligible)
    meta=pilot.metadata(bank)
    clean=np.load(pilot.local(Path(meta['annotations']['clean'][0])))
    query=pilot.unit(np.vstack([full[val],test]))
    ytrue=np.r_[clean[val],truth]
    x=pilot.unit(x)
    t=transition(near)
    rows=[]
    orders={}
    for c in ['clean']+(['cifar100n'] if bank!='imagenet50' else []):
        for name in ['walk','rival']:
            ids=select(name,x,g,t,labels[c],parent)
            scores=pilot.evaluate(name,bank,c,meta,eligible,labels[c],ids,parent,x,query,ytrue,len(val))
            rows.append(scores.assign(radius=RADII[bank]))
            orders[c+'_'+name]=ids
            print(bank,c,name,'val',scores.val_nn[:14].mean(),flush=True)
    np.savez_compressed(HERE/f'walk_{bank}.npz',**orders)
    pd.concat(rows).to_csv(HERE/f'walk_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__':run(sys.argv[1])
