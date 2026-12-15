"""Compare directed local balls and one smoothed target vote with closer-disagreement."""
import sys
import closer
import numpy as np
import pandas as pd
from scipy import sparse
from noise_transfer import FIXED,HERE,geometry,inputs,pilot,score

VARIANTS=['floor','peers','smooth']

class Neighborhood:
    def __init__(self, x, incidence):
        # Each row is a candidate and each column is a target.
        self.g=g=incidence.astype(bool).tocsr()
        g.sort_indices()
        assert g.has_canonical_format and g.diagonal().all() and g.shape==(len(x),len(x))
        row=np.repeat(np.arange(len(x)),np.diff(g.indptr))
        sim=np.empty(g.nnz,np.float32)
        for start in range(0,g.nnz,2048):
            s=slice(start,start+2048)
            sim[s]=np.einsum('ij,ij->i',x[row[s]],x[g.indices[s]],optimize=False)
        self.sim=sim
        self.transpose=sparse.csr_matrix((sim,g.indices,g.indptr),shape=g.shape).T.tocsr()
        assert self.transpose.nnz==g.nnz

    def choose(self,best,selected,weight,count,check=None):
        g,r=self.g,self.transpose
        allow=self.sim>best[g.indices]
        covered=np.zeros(len(best),bool)
        covered[selected]=True
        w=weight.copy()
        w[covered]=0
        batch=[]
        def initial():
            value=np.add.reduceat(np.where(allow,w[g.indices],0),g.indptr[:-1])
            value[selected]=-1
            value[batch]=-1
            return value
        gain=initial()
        for _ in range(count):
            i=gain.argmax()
            if gain[i]<=0:
                w=(~covered).astype(np.int64)
                gain=initial()
                i=gain.argmax()
                # An exhausted tiny pool may leave only zero-gain ties.
                assert gain[i]>=0
            if check is not None:check(gain,w,covered,batch)
            batch.append(i)
            s=slice(*g.indptr[i:i+2])
            js=g.indices[s][allow[s]]
            js=js[~covered[js]]
            covered[js]=True
            for j in js:
                if w[j]:
                    sl=slice(*r.indptr[j:j+2])
                    gain[r.indices[sl][r.data[sl]>best[j]]] -= w[j]
            assert gain[i]==0
            gain[i]=-1
        return np.asarray(batch)

def peer_graph(near):
    n,k=near.shape
    target=np.repeat(np.arange(n),k)
    h=sparse.csr_matrix((np.ones(n*k,bool),(near.ravel(),target)),shape=(n,n))
    h.setdiag(True)
    assert (h.getnnz(axis=0)==k+1).all()
    h.sort_indices()
    return h

def acquire(x,near,graph,y,parent,smooth=False):
    n=len(x)
    best=np.full(n,-np.inf,np.float32)
    nearest=np.zeros(n,int)
    bound=best.copy()
    ids=parent[:100]
    for offset in range(0,1900,100):
        batch=ids[offset:offset+100]
        scores=x@x[batch].T
        k=scores.argmax(1)
        v=scores[np.arange(n),k]
        nearest=np.where(v>best,k+offset,nearest)
        best=np.maximum(best,v)
        # Use the same dot-product accumulation for the strict tie test on arcs.
        closer.update(graph.g,graph.sim,bound,batch)
        w=pilot.weight('pc_every_vote',x,near,None,None,nearest,ids,y[ids])
        if smooth:
            w=w+w[near].sum(axis=1)
        new=graph.choose(bound,ids,w,100)
        ids=np.r_[ids,new]
    return ids

def run(b):
    x,test,truth,eligible,y,frozen,_,near,_,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,_,parent=geometry(b,x,frozen)
    h=peer_graph(near)
    old=np.load(HERE/f'noise_fixed_{b}.npz')
    out={}
    rows=[]
    for m,d in [('fixed',g),('floor',g.maximum(h)),('peers',h),('smooth',g)]:
        graph=Neighborhood(x,d)
        for c,v in y.items():
            ids=acquire(x,near,graph,v,parent,m=='smooth')
            if m=='fixed':
                np.testing.assert_array_equal(ids,old[c+'_disagreement'])
            else:
                rows.extend(score(b,c,m,FIXED[b],ids,parent,eligible,v,annotations,x,test,truth))
                out[c+'_'+m]=ids
            print(b,m,c,len(rows),'checked',flush=True)
        del graph
    pd.DataFrame(rows).to_csv(HERE/f'noise_radius_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'noise_radius_{b}.npz',**out)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
