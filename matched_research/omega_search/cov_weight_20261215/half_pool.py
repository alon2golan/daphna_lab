"""Generate fresh disjoint halves without changing the candidate or the reference rules."""
from pathlib import Path
import sys
import tempfile
import hashlib

import numpy as np
import pandas as pd

from cover_chance import HERE,BANKS,sha,cover,pilot,max_weight
from spectral_basis import graph_basis
from immediate import immediate,kernels
from grid_validation import radii,build,graph
from averaged import mean_ball
from fraction import lazy
from evidence import cases
import consensus
import selector

SEED=20261216
LIMIT=1400
STEPS=range(100,LIMIT+1,100)
WORK=Path('/private/tmp/cov-half-20261216')


def split(n,h):
    return np.sort(np.array_split(np.random.default_rng(SEED).permutation(n),2)[h])


def data(b,h):
    assert b in BANKS and h in (0,1)
    raw,_,_,eligible,y,_,_=pilot.validated(b)
    assert 'clean' in y and (b=='imagenet50' or 'cifar100n' in y)
    ix=split(len(raw),h)
    return raw[ix],eligible[ix],{c:y[c][ix] for c in cases(b)}


def matrices(x,out):
    n=len(x)
    near=np.empty((n,13),dtype=np.int32)
    matrix=np.lib.format.open_memmap(out,mode='w+',dtype=np.float32,shape=(n,n))
    norm=np.sum(x*x,axis=1)
    for s in range(0,n,192):
        t=min(n,s+192)
        dot=x[s:t]@x.T
        d=np.maximum(0,norm[s:t,None]+norm[None,:]-2*dot)
        block=np.exp(-d)
        matrix[s:t,:]=block
        if s:matrix[s:t,:s]=matrix[:s,s:t].T
        np.fill_diagonal(matrix[s:t,s:t],1.)
        np.fill_diagonal(dot[:,s:t],-np.inf)
        pick=np.argpartition(-dot,12,axis=1)[:,:13]
        near[s:t]=pick
    matrix.flush()
    assert not (near==np.arange(n)[:,None]).any()
    return near,matrix


def prepare(b,h):
    import local_check
    local_check.torch.set_num_threads(1)
    from vast_noisy.herding20261119 import study
    assert pilot.digest(Path(study.__file__))==consensus.STUDY_PIN
    raw,eligible,y=data(b,h)
    x=np.ascontiguousarray(pilot.unit(raw),dtype='f')
    directory=WORK/b/str(h)
    directory.mkdir(parents=True,exist_ok=True)
    paths={}
    print(b,h,len(x),'geometry',flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        near,rbf=matrices(x,Path(folder)/'rbf.npy')
        unit=np.ones(len(x))
        first,gains=study.query(rbf,np.empty(0,int),unit)
        assert len(first)==100 and gains.min()>0
        selector.prepare(rbf,first,directory)
        next100,gains=study.query(rbf,first,unit)
        mh=max_weight.Continuation(directory)
        a,alt=mh.query(unit)
        np.testing.assert_array_equal(a,next100)
        np.testing.assert_allclose(alt/(len(x)-100),gains,atol=1e-13)
        del rbf
    paths['maxherding']=np.r_[first,a,mh.query(unit,LIMIT-200)[0]]
    print(b,h,'dense checked',flush=True)
    grid=list(radii(b))
    edge=build(x,grid)
    for j,r in enumerate(grid):
        g=graph(edge,j+1)
        paths['pc'+str(r)]=pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),LIMIT)
    z,vals,error=graph_basis(near,50 if b=='imagenet50' else 100)
    print(b,h,'spectrum',error,flush=True)
    g=mean_ball(edge,[3,4,5],4,graph(edge,4))
    g.data/=3
    k=next(kernels(g,near,z))[1]
    paths['unit']=lazy(k,np.array([],int),LIMIT)
    paths['now3']=immediate(k,z,limit=LIMIT)
    for m in ['positive','poisson']:paths[m]=cover(k,z,m,limit=LIMIT)
    assert len(set(paths[m][0] for m in ['unit','now3','positive','poisson']))==1
    assert len(paths)==12 and all(len(a)==len(np.unique(a))==LIMIT for a in paths.values())
    np.savez_compressed(HERE/f'half_pool_{b}_{h}.npz',eligible=eligible,**paths)
    print(b,h,'saved',sha(eligible),flush=True)


def neural(b,h):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    raw,eligible,y=data(b,h)
    x=np.ascontiguousarray(pilot.unit(raw),dtype='f')
    directory=WORK/b/str(h)
    consensus.STORE=directory/'margin'
    original=np.load(HERE/f'half_pool_{b}_{h}.npz')
    np.testing.assert_array_equal(original['eligible'],eligible)
    paths={}
    log=[]
    for c,v in y.items():
        probe=consensus.Probe(b,x,raw,eligible,lambda ids:v[ids],50 if b=='imagenet50' else 100)
        engine=max_weight.Continuation(directory)
        ids=original['maxherding'][:100].copy()
        np.testing.assert_array_equal(np.load(directory/'first.npy'),ids)
        for n in list(STEPS)[:-1]:
            weights=probe.weights('calibrated',ids)
            chosen,gains=engine.query(weights)
            assert gains.min()>0 and len(ids)==n
            ids=np.r_[ids,chosen]
        assert len(ids)==len(np.unique(ids))==LIMIT
        np.testing.assert_array_equal(probe.observed,v[ids[:-100]])
        paths[c]=ids
        log.extend(dict(row,bank=b,half=h,condition=c,order_digest=sha(ids)) for row in probe.rows)
        np.savez_compressed(HERE/f'half_pool_u_{b}_{h}.npz',**paths)
        pd.DataFrame(log).to_csv(HERE/f'half_pool_u_{b}_{h}.csv',index=False,float_format='%.9f')


def paths(b,h,c):
    with np.load(HERE/f'half_pool_{b}_{h}.npz') as orders:
        a={m:orders[m] for m in orders.files if m!='eligible'}
    a['uherding']=np.load(HERE/f'half_pool_u_{b}_{h}.npz')[c]
    return a


def lock():
    out=[]
    for b in BANKS:
        pools=[]
        for h in [0,1]:
            _,e,y=data(b,h)
            np.testing.assert_array_equal(e,np.load(HERE/f'half_pool_{b}_{h}.npz')['eligible'])
            pools.append(e)
            logs=pd.read_csv(HERE/f'half_pool_u_{b}_{h}.csv')
            for c,v in y.items():
                orders=paths(b,h,c)
                assert len(orders)==13
                np.testing.assert_array_equal(orders['maxherding'][:100],orders['uherding'][:100])
                f=logs[logs.condition.eq(c)]
                assert len(f)==13 and f.order_digest.eq(sha(orders['uherding'])).all()
                for row in f.itertuples():
                    ids=orders['uherding'][:row.budget]
                    assert row.membership_key==pilot.membership(e[ids],v[ids])
                for m,a in orders.items():
                    assert len(a)==len(np.unique(a))==LIMIT and a.min()>=0 and a.max()<len(e)
                    out.append(dict(bank=b,half=h,condition=c,method=m,seed=SEED,eligible_sha=sha(e),
                         order_digest=sha(a),annotation_sha256=pilot.metadata(b)['annotations'][c][1]))
        assert not np.intersect1d(*pools).size
    t=pd.DataFrame(out)
    assert len(t)==130 and t[t.bank.ne('imagenet50')].groupby('half').eligible_sha.nunique().eq(1).all()
    blob=t.to_csv(index=False).encode()
    p=HERE/'half_pool_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(len(t),hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        b,h=sys.argv[1],int(sys.argv[2])
        if sys.argv[3] in ('prepare','both'):prepare(b,h)
        if sys.argv[3] in ('neural','both'):neural(b,h)
