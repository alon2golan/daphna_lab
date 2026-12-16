"""Change one-chance disagreement to two distinct chances or the ordinary uncovered set."""
import hashlib
import sys
import numpy as np
import pandas as pd

from available import ALL, BANKS, HERE, inputs, sha, pilot, geometry, closer
from available_start import start_picker
from noise_cpu import cases

RULES=['two_chances','uncovered_only']
NEW=RULES+['mix_'+m for m in RULES]
REFS=['disagreement','available','mix_disagreement','mix_available']
TRIAL=REFS+NEW


def chance(d,m,covered):
    d=np.asarray(d,dtype=np.int64)
    m=np.asarray(m,dtype=np.int64)
    assert d.min()>0 and np.all((0<=m)&(m<=d))
    assert (d[covered]>=2).all() and np.array_equal(d[~covered],m[~covered])
    return np.divide(m*(m-1),d*(d-1),out=np.ones(len(d)),where=covered)


def pick(rule,start):
    def choose(g,edges,threshold,ids,w,current):
        if not len(ids):return start.copy()
        seen=np.isfinite(threshold)
        if rule=='uncovered_only':
            return pilot.pick(g,seen,w)
        assert rule=='two_chances'
        d=np.diff(g.indptr)
        m=np.add.reduceat(edges>np.repeat(threshold,d),g.indptr[:-1],dtype=np.int64)
        # A labeled singleton has no vote. Remove labeled rows before applying the formula.
        free=np.ones(len(d),bool)
        free[ids]=False
        factor=np.zeros(len(d))
        factor[free]=chance(d[free],m[free],seen[free])
        return closer.choose(g,edges,threshold,ids,np.rint(100000*w*factor).astype(np.int64))
    return choose


def original(b,c,m):
    key='available_mix' if m.startswith('mix_') else 'available'
    return np.load(HERE/f'{key}_{b}.npz')[c+'_'+m]


def acquire(b,c,v,x,near,g,edges,base,mix,m):
    start=mix if m.startswith('mix_') else base[:100]
    rule=m.removeprefix('mix_')
    choose=pick(rule,start) if m in NEW else start_picker(start,rule)
    a=pilot.order('pc_closer_every_vote',x,x,near,g,v,start,edges,choose=choose)
    np.testing.assert_array_equal(a[:100],start)
    if m in REFS:np.testing.assert_array_equal(a,original(b,c,m))
    if m=='uncovered_only' and b in BANKS and c in cases(b):
        np.testing.assert_array_equal(a,np.load(HERE/f'guard_orders_{b}.npz')[c+'_pc_target'])
    return a


def build(b,part,n):
    x,_,_,_,y,ball,_,near,_,_=inputs(b)
    assert b in ALL and (b=='imagenet50' or 'cifar100n' in y)
    g,edges,base=geometry(b,x,ball)
    mix=np.load(HERE/f'peer_diversity_{b}.npz')['instantf'][:100]
    out={}
    for c in list(y)[part::n]:
        methods=TRIAL if c=='clean' else NEW
        for m in methods:
            out[c+'_'+m]=acquire(b,c,y[c],x,near,g,edges,base,mix,m)
        print(b,c,'verified',flush=True)
    p=HERE/f'two_chances_{b}_{part}.npz'
    if p.exists():
        old=np.load(p)
        assert set(old.files)==set(out)
        for k,v in out.items():np.testing.assert_array_equal(v,old[k])
    else:np.savez_compressed(p,**out)


def sequences(b):
    parts=[np.load(HERE/f'two_chances_{b}_{i}.npz') for i in range(3 if b=='imagenet50' else 1)]
    a={k:p[k] for p in parts for k in p.files}
    assert len(a)==sum(len(p.files) for p in parts)
    return a


def lock():
    rows=[]
    for b in ALL:
        saved=sequences(b)
        controls=np.load(HERE/f'available_{b}.npz')
        conditions=[name.split('_')[0] for name in controls.files if name.endswith('_fine_pc')]
        assert len(conditions)==(9 if b=='imagenet50' else 10)
        for c in conditions:
            for m in TRIAL:
                ref='mix_available' if m.startswith('mix_') else 'available'
                key=c+'_'+m
                a=saved[key] if m in NEW or c=='clean' else original(b,c,m)
                if m in REFS:np.testing.assert_array_equal(a,original(b,c,m))
                anchor=original(b,c,ref)
                np.testing.assert_array_equal(a[:100],anchor[:100])
                assert len(np.unique(a))==len(a)==2000
                rows.append(dict(bank=b,condition=c,method=m,order_digest=sha(a),
                                 changed=len(np.setdiff1d(a[:1400],anchor[:1400]))))
    assert len(rows)==49*8
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    path=HERE/'two_chances_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        b=sys.argv[1]
        build(b,int(sys.argv[2]) if len(sys.argv)>2 else 0,3 if b=='imagenet50' else 1)
