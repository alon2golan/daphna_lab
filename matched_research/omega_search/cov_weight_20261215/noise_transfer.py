"""Matched fixed-radius acquisition. See NOISE_TRANSFER.md for the two target weights."""
import sys
import numpy as np
import pandas as pd
from grid_validation import build, graph, radii
from links import inputs, HERE, pilot, membership

FIXED=dict(byol=600,simclr=650,moco=625,barlow=650,imagenet50=825)
BUDGETS=range(100,2001,100)
RULES=['disagreement','reliability']

def probability(a,c):
    return (1+np.sqrt(max(0,(c-1)*(c*a-1))))/c

def estimate(x,y,c):
    cosine=x@x.T
    np.fill_diagonal(cosine,-np.inf)
    a=np.mean(y==y[cosine.argmax(axis=1)])
    return probability(a,c)

def target(name,x,near,g,covered,current,ids,observed):
    disagreement=pilot.weight('pc_every_vote',x,near,g,covered,current,ids,observed)
    if not len(ids) or name=='pc_disagreement':
        return disagreement
    assert name=='pc_reliability'
    p=estimate(x[ids],observed,50 if len(x)==57847 else 100)
    # Exact integer vote updates. Only the common offset needs rounding.
    return np.maximum(0,disagreement*100000-round(13*100000*(1-p)))

def geometry(b,x,frozen):
    r=FIXED[b]
    if b in ('imagenet50','moco'):
        grid=list(radii(b))
        g=graph(build(x,grid),grid.index(r)+1)
    else:
        g=frozen
    assert g.has_canonical_format and g.diagonal().all() and (g!=g.T).nnz==0
    rids=np.load(HERE/f'scale_{b}.npz')[f'plain_{r}']
    np.testing.assert_array_equal(pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000),rids)
    row=np.repeat(np.arange(len(x)),np.diff(g.indptr))
    sim=np.empty(g.nnz,np.float32)
    for start in range(0,g.nnz,2048):
        s=slice(start,start+2048)
        sim[s]=np.einsum('ij,ij->i',x[row[s]],x[g.indices[s]],optimize=False)
    return g,sim,rids

def score(b,c,method,r,ids,parent,eligible,v,annotations,x,test,truth):
    assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
    np.testing.assert_array_equal(ids[:100],parent[:100])
    similarities=test@x[ids].T
    for n in BUDGETS:
        pred=v[ids[similarities[:,:n].argmax(axis=1)]]
        yield dict(bank=b,condition=c,budget=n,method=method,seed=0,radius=r/1000,
                   annotation_sha256=annotations[c][1],membership_key=membership(eligible[ids[:n]],v[ids[:n]]),
                   changed=len(np.setdiff1d(ids[:n],parent[:n])),one_nn=100*np.mean(pred==truth))

def run(b):
    x,test,truth,eligible,y,frozen,_,near,_,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,sim,parent=geometry(b,x,frozen)
    rows=[]
    orders={}
    r=FIXED[b]
    for c,v in y.items():
        for method in RULES:
            ids=pilot.order('pc_closer_'+method,x,x,near,g,v,parent,sim,score=target)
            orders[c+'_'+method]=ids
            if b=='simclr' and method=='disagreement':
                old=HERE/b/'orders'/c/'pc_closer_every_vote.npz'
                if old.exists():
                    np.testing.assert_array_equal(ids,np.load(old)['local'])
                archived=pd.read_csv(HERE/'accuracy.csv')
                archived=archived[(archived.bank==b)&(archived.condition==c)&
                                  (archived.method=='pc_closer_every_vote')].sort_values('budget')
                assert len(archived)==20
                assert [membership(eligible[ids[:n]],v[ids[:n]]) for n in BUDGETS]==archived.membership_key.tolist()
            rows.extend(score(b,c,method,r,ids,parent,eligible,v,annotations,x,test,truth))
        print(b,c,len(rows),'checked',flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'noise_fixed_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'noise_fixed_{b}.npz',**orders)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
