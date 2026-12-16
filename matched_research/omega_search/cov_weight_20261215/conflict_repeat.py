"""Downweight a disputed replacement only for a recurrent pair of annotations."""
import sys
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import pilot
from conflict_controls import order as control_order
import closer
from radius_repeats import BANKS, ORIGINAL, CASES, HERE, LEAD
from mass_balance import KEY,stats,comparisons,sha


def repeated(z,labels):
    """Each unordered nearest-neighbor pair contributes at most once."""
    n=len(z)
    c=int(labels.max())+1
    sim=z@z.T
    np.fill_diagonal(sim,-np.inf)
    i=np.arange(n)
    j=sim.argmax(axis=1)
    # An edge to a lower index is redundant iff it is mutual.
    u=(labels!=labels[j])&((i<j)|(j[j]!=i))
    a,b=labels[u],labels[j[u]]
    counts=np.bincount(a*c+b,minlength=c*c).reshape(c,c)
    counts=counts+counts.T
    return np.maximum(0,counts-1)/np.maximum(1,counts.sum(axis=1,keepdims=True)-1)


def score(rule,z,near,g,covered,current,selected,observed):
    if not len(selected):
        return np.ones(len(z),np.int64)
    _,labels=np.unique(observed,return_inverse=True)
    centers=np.zeros((labels.max()+1,z.shape[1]),dtype=z.dtype)
    np.add.at(centers,labels,z[selected])
    votes=(z@pilot.unit(centers).T).argmax(axis=1)[near]
    a=labels[current,None]
    disagree=votes!=a
    if rule=='pc_every_vote':
        return disagree.sum(axis=1,dtype=np.int64)
    assert rule=='pc_repeat'
    ratio=repeated(z[selected],labels)
    weight=(disagree*(1-covered[:,None]*ratio[a,votes])).sum(axis=1)
    return np.rint(weight*100000).astype(np.int64)


def inputs(b):
    x,near,g,e,y,test,truth=pilot.validated(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    if b=='imagenet50':
        path=pilot.CACHE/'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert pilot.digest(path)==pilot.R85
        g=load_npz(path).astype(bool).tocsr()
    g.sort_indices()
    assert (g!=g.T).nnz==0 and g.diagonal().all()
    first=np.load(HERE/f'scale_{b}.npz')[f'plain_{ORIGINAL[b]}']
    x=pilot.unit(x)
    return x,near,g,e,y,pilot.unit(test),truth,first,closer.distances(b,g,x)


def run(b):
    x,near,g,e,y,_,_,first,edges=inputs(b)
    path=HERE/f'conflict_repeat_{b}.npz'
    orders={}
    for c in ['asym50','asym40','sym50','clean',*sorted(set(y)-{'clean','asym50','asym40','sym50'})]:
        ref=control_order(b,c)
        if c in ('asym50','cifar100n'):
            replay=pilot.order(LEAD,x,x,near,g,y[c],first,edges,score=score)
            np.testing.assert_array_equal(replay,ref)
        new=pilot.order('pc_closer_repeat',x,x,near,g,y[c],first,edges,score=score)
        assert len(new)==len(np.unique(new))==2000
        np.testing.assert_array_equal(new[:100],ref[:100])
        np.testing.assert_array_equal(new[:100],first[:100])
        orders[c]=new
        print(b,c,len(np.setdiff1d(new[:1400],ref[:1400])),flush=True)
    if path.exists():
        with np.load(path) as stored:
            for c,v in orders.items():np.testing.assert_array_equal(v,stored[c])
    else:np.savez_compressed(path,**orders)


def lock():
    rows=[]
    for b in BANKS:
        selected=np.load(HERE/f'conflict_repeat_{b}.npz')
        meta=pilot.metadata(b)['annotations']
        assert set(selected.files)==set(meta)
        for c,a in selected.items():
            ref=control_order(b,c)
            np.testing.assert_array_equal(ref[:100],a[:100])
            assert len(np.unique(a))==len(a)==2000
            rows.append(dict(bank=b,condition=c,annotation_sha256=meta[c][1],parent=sha(ref),candidate=sha(a)))
    assert len(rows)==29
    path=HERE/'conflict_repeat_lock.csv'
    bts=pd.DataFrame(rows).to_csv(index=False).encode()
    if path.exists():assert path.read_bytes()==bts
    else:path.write_bytes(bts)
    print('Locked',pilot.digest(path))


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
