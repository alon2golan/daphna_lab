"""Repeat the historical strict-radius scan at each new encoder, without changing the primary result."""
import numpy as np
import pandas as pd
import sys
from scipy import sparse
from transfer_votes import ROOT,load,BASE,HERE,metadata,pilot,membership,peers,fraction,versions,graph_basis
sys.path.insert(0,str(BASE/'radius_screen_20261212'))
from geometry import thresholds,RADII

def pc(g):
    score=np.diff(g.indptr).copy()
    remaining=np.ones(len(score),bool)
    seq=[]
    for _ in range(1400):
        i=int(score.argmax())
        if score[i]==0:
            assert not remaining.any()
            break
        ids=g.indices[slice(*g.indptr[i:i+2])]
        js=ids[remaining[ids]]
        assert len(js)==score[i]
        remaining[js]=False
        for j in js:
            score[g.indices[slice(*g.indptr[j:j+2])]]-=1
        seq.append(i)
    assert len(set(seq))==len(seq)
    return np.array(seq)

def scan(bank):
    x,test,truth,eligible,y,pinned=load(bank)
    raw=np.load(ROOT/bank/'train.npy',mmap_mode='r')
    full=np.load(ROOT/bank/'train_targets.npy')
    validation=np.setdiff1d(np.arange(len(full)),eligible)
    val=pilot.unit(raw[validation])
    meta=metadata('byol')
    def measure(radius,m,ids):
        sim=test@x[ids].T
        vs=val@x[ids].T
        records=[]
        for b in range(100,1401,100):
            sel=ids[:b]
            pred=sel[sim[:,:b].argmax(1)]
            predv=sel[vs[:,:b].argmax(1)]
            for c,labels in y.items():
                records.append(dict(bank=bank,radius=radius/100,method=m,budget=b,condition=c,seed=0,
                    annotation_sha256=meta['annotations'][c][1],membership_key=membership(eligible[sel],labels[sel]),
                    one_nn=100*np.mean(labels[pred]==truth),validation=100*np.mean(labels[predv]==full[validation])))
        return pd.DataFrame(records)
    path=ROOT/bank/'edges.npz'
    if not path.is_file():
        e=thresholds(raw[eligible])
        sparse.save_npz(path,e,compressed=False)
    else:e=sparse.load_npz(path)
    print(bank,e.nnz,'edges',flush=True)
    def graph(r):
        if r==65:return pinned
        g=sparse.csr_matrix((e.data<=r,e.indices.copy(),e.indptr.copy()),shape=e.shape)
        g.eliminate_zeros()
        g.sort_indices()
        return g
    orders={}
    scores=[]
    for r in RADII:
        ids=pc(graph(r))
        orders[f'pc{r}']=ids
        if len(ids)<1400:
            print(bank,r,'exhausted',len(ids),flush=True)
            continue
        if r==65:np.testing.assert_array_equal(ids,np.load(HERE/f'transfer_{bank}.npz')['probcover'][:1400])
        scores.append(measure(r,'probcover',ids))
    frame=pd.concat(scores)
    stats=frame[frame.condition.eq('clean')].groupby('radius')[['one_nn','validation']].mean()
    print(bank,stats.round(3).to_string(),flush=True)
    optimal=round(100*stats.one_nn.idxmax())
    if optimal!=65:
        near=peers(x)
        z,_,_=graph_basis(near,100)
        g=graph(optimal)
        h,_=fraction.support(g,near)
        k=next(k for m,k in versions(g,h,z) if m=='source')
        sol=fraction.lazy(k,np.array([],int),1400)
    else:
        sol=np.load(HERE/f'transfer_{bank}.npz')['cold_source'][:1400]
    orders['cold_source']=sol
    scores.append(measure(optimal,'cold_source',sol))
    pd.concat(scores).to_csv(HERE/f'grid_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'grid_{bank}.npz',**orders)
if __name__=='__main__':
    for bank in sys.argv[1:]:scan(bank)
