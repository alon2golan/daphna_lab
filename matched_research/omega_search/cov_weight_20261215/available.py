"""Reweight a disputed target by the fraction of its ball that can still replace its label."""
import hashlib
import sys

import numpy as np
import pandas as pd

import closer
from noise_transfer import geometry, FIXED, score
from peer_diversity import ALL, BANKS, HERE, inputs, pilot, sha, stats, comparisons, KEY, PAIR
from grid_validation import validation

RULES=['available','equal_total']
PARENT='disagreement'
METHODS=['fine_pc',PARENT,*RULES]


def reweight(weights,d,m,rule):
    assert np.all((m>=0)&(m<=d)) and d.min()>0
    if rule=='available':factor=m/d
    elif rule=='equal_total':factor=np.divide(d,m,out=np.zeros(len(d)),where=m>0)
    else:raise ValueError(rule)
    # At most 13 times the total initial degree, before the first pick.
    assert 13*int(d.sum())*100000<2**63
    return np.rint(100000*weights*factor).astype(np.int64)


def picker(rule):
    def choose(g,edges,threshold,ids,w,current):
        if len(ids) and rule!=PARENT:
            # Symmetric CSR stores eligible incoming edges by target as well.
            d=np.diff(g.indptr)
            m=np.add.reduceat(edges>np.repeat(threshold,d),g.indptr[:-1],dtype=np.int64)
            w=reweight(w,d,m,rule)
        return closer.choose(g,edges,threshold,ids,w)
    return choose


def build(b):
    x,_,_,_,y,ball,_,near,_,_=inputs(b)
    assert b in ALL and (b=='imagenet50' or 'cifar100n' in y)
    g,edges,base=geometry(b,x,ball)
    parent=np.load(HERE/f'noise_fixed_{b}.npz')
    old=np.load(HERE/f'support_mass_{b}.npz')
    seq={}
    for c,v in y.items():
        seq[c+'_fine_pc']=base
        for rule in [PARENT,*RULES]:
            ids=pilot.order('pc_closer_every_vote',x,x,near,g,v,base,edges,choose=picker(rule))
            np.testing.assert_array_equal(ids[:100],base[:100])
            if rule==PARENT:
                np.testing.assert_array_equal(ids,parent[c+'_'+PARENT])
                np.testing.assert_array_equal(ids,old[c+'_'+PARENT])
            seq[c+'_'+rule]=ids
        print(b,c,'paired',flush=True)
    p=HERE/f'available_{b}.npz'
    if p.exists():
        saved=np.load(p)
        for k,v in seq.items():np.testing.assert_array_equal(v,saved[k])
    else:np.savez_compressed(p,**seq)


def lock():
    rows=[]
    for b in ALL:
        a=np.load(HERE/f'available_{b}.npz')
        ref=np.load(HERE/f'support_mass_{b}.npz')
        for name in ref.files:
            if name.partition('_')[2]!=PARENT:continue
            c=name.split('_')[0]
            for m in METHODS:
                key=c+'_'+m
                ids=a[key]
                if m in ('fine_pc',PARENT):np.testing.assert_array_equal(ids,ref[key])
                np.testing.assert_array_equal(ids[:100],ref[name][:100])
                assert len(ids)==len(np.unique(ids))==2000
                rows.append(dict(bank=b,condition=c,method=m,order_digest=sha(ids),
                    changed=len(np.setdiff1d(ids[:1400],ref[name][:1400]))))
    assert len(rows)==196 and len({(r['bank'],r['method'],r['condition']) for r in rows})==196
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    path=HERE/'available_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print('Available',hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:build(sys.argv[1])
