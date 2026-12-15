"""Build radius alternatives and lock choices before any evaluation on test examples."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from links import inputs,HERE,pilot
from size_study import support,transition
from coherence import agree,integer
from fraction import lazy
from transfer_votes import PINS,ROOT
from transfer_table import BANKS
from spread import RADII

RULES=['plain','cold_source','mutual_source']

def radii(b):
    start=775 if b=='imagenet50' else 550
    return range(start,start+151,25)

def build(x,r):
    rr=np.array(list(r),dtype=np.float32)/1000
    norm=np.sum(x*x,axis=1)
    blocks=[]
    n=len(x)
    for lo in range(0,n,256):
        hi=min(n,lo+256)
        sim=x[lo:hi]@x[lo:].T
        i,j=np.nonzero(sim>1-rr[-1]**2/2-2e-5)
        ok=j>i
        i,j=i[ok],j[ok]
        dist=np.sqrt(np.maximum(norm[i+lo]+norm[j+lo]-2*sim[i,j],0))
        k=np.searchsorted(rr,dist,side='right')+1
        keep=k<=len(rr)
        blocks.append(sparse.csr_matrix((k[keep].astype(np.uint8),(i[keep],lo+j[keep])),shape=(hi-lo,n)))
    upper=sparse.vstack(blocks,format='csr')
    return (upper+upper.T+sparse.eye(n,format='csr',dtype=np.uint8)).tocsr()

def graph(edge,idx):
    g=sparse.csr_matrix((edge.data<=idx,edge.indices.copy(),edge.indptr.copy()),shape=edge.shape)
    g.eliminate_zeros()
    g.sort_indices()
    assert g.has_canonical_format and g.diagonal().all()
    return g

def validation(b,eligible):
    if b in PINS:
        path=ROOT/b/'train.npy'
    else:
        path=pilot.local(pilot.CASE[b][1])
    full=np.load(path,mmap_mode='r')
    clean=np.load(path.with_name('train_targets.npy'))
    val=np.setdiff1d(np.arange(len(full)),eligible)
    assert len(val)==(6427 if b=='imagenet50' else 5000)
    assert len(np.intersect1d(eligible,val))==0 and len(eligible)+len(val)==len(full)
    return pilot.unit(full[val]),clean[val]

def run(b):
    x,_,_,e,y,frozen,old,near,z,_=inputs(b)
    val,truth=validation(b,e)
    ref={'plain':old['probcover'] if b in PINS else np.load(HERE/f'spread_{b}.npz')['plain'],
         'cold_source':old['cold_source'],'mutual_source':np.load(HERE/f'links_{b}.npz')['mutual_source']}
    hist=round(1000*RADII.get(b,.65))
    grid=list(radii(b))
    h=[transition(support(near,m)) for m in (False,True)]
    edge=build(x,grid)
    trials=[]
    orders={}
    for r in [hist,*[x for x in grid if x!=hist]]:
        g=graph(edge,grid.index(r)+1)
        if r==hist:
            print(b,len(val),'anchor check',(g!=frozen).nnz,flush=True)
            assert (g!=frozen).nnz<=10
            g=frozen
        a=agree(g,z)
        scores=[]
        for i,name in enumerate(RULES):
            if i==0:
                ids=pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000)
            else:
                ids=lazy(integer(a@h[i-1]),np.array([],int),2000)
            assert len(ids)==len(np.unique(ids))==2000
            if r==hist:np.testing.assert_array_equal(ids,ref[name])
            sim=val@x[ids[:1400]].T
            correct=[int(np.sum(y['clean'][ids[sim[:,:budget].argmax(1)]]==truth)) for budget in range(100,1401,100)]
            orders[f'{name}_{r}']=ids
            scores.append(round(100*np.mean(correct)/len(truth),3))
            trials.append(dict(bank=b,rule=name,radius=r,edges=g.nnz,isolated=np.mean(np.diff(g.indptr)==1),
                               valid_count=len(truth),correct=sum(correct),accuracy=100*np.mean(correct)/len(truth)))
        print(b,r,scores,flush=True)
    frame=pd.DataFrame(trials).sort_values(['rule','radius'])
    frame['chosen']=False
    for name,d in frame.groupby('rule'):
        assert len(d)==7
        frame.loc[d.correct.idxmax(),'chosen']=True
    np.savez_compressed(HERE/f'scale_{b}.npz',**orders)
    frame.to_csv(HERE/f'scale_lock_{b}.csv',index=False,float_format='%.8f')

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
