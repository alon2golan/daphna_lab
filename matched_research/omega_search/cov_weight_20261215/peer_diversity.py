"""Target importance from two different neighbors, evaluated on unmodified kernels too."""
import hashlib
import sys

import numpy as np
import pandas as pd

from angular import centered, parent
from ball_repair import geometry
from cover_chance import cover, gaussian
from mass_balance import ALL, BANKS, HERE, KEY, PAIR, inputs, make_kernel, pilot, sha, stats, comparisons
from view_average import ViewScreen, report, past


RULES = ['diverse_pair', 'agree_pair']
PATH = ['path_ratio','inverse_path']
PURE = ['pc', 'pc100', 'mh']


def pair_score(near, z):
    n,k = near.shape
    assert n==len(z) and k>=2 and not (near==np.arange(n)[:,None]).any()
    assert np.all(np.diff(np.sort(near,axis=1),axis=1)>0)
    z=np.asarray(z,dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,atol=2e-6)
    i,j=np.triu_indices(k,1)
    q=np.empty(n)
    for start in range(0,n,512):
        sub=slice(start,start+512)
        t=z[near[sub]]
        q[sub]=np.square((t@t.swapaxes(1,2))[:,i,j]).mean(axis=1)
    assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1+1e-5
    return q.clip(0,1)


def prior(q,m):
    if m in ('instantf','unit'):return np.ones(len(q))
    if m=='diverse_pair':return 2-q
    if m=='agree_pair':return 1+q
    if m=='path_ratio':return q
    if m=='inverse_path':return 1/q
    raise ValueError(m)


class Weight:
    def __init__(self, q, method, z=None, f=None):
        self.factor=100000*prior(q,method)
        self.weights=np.rint(self.factor).astype(np.int64)
        self.z=None if z is None else np.ascontiguousarray(z,dtype=float)
        self.f=f
        self.total=np.zeros(len(q))

    def update(self,i):
        if self.z is None:return self.weights
        a=self.z@self.z[i]
        b=(self.f@self.f[i]).astype(float)
        self.total+=(a*a+b*b)/2
        w=np.rint(self.factor/(1+self.total)).astype(np.int64)
        assert (w<=self.weights).all() and w.min()>0
        self.weights=w
        return w


def generate(b, direct=False, route=False):
    x,_,_,_,y,ball,_,near,z,_=inputs(b)
    assert b in (BANKS if direct else ALL) and (b=='imagenet50' or 'cifar100n' in y)
    rules=PATH if route else RULES
    if route:
        stored=np.load(HERE/f'path_reach_{b}.npz')
        q=stored['reach']/stored['degree']
        assert q.shape==(len(x),) and q.min()>=1 and np.isfinite(q).all()
    else:
        q=pair_score(near,z)
    result={'q':q}
    print(b,'target statistic',np.quantile(q,[.1,.5,.9]),flush=True)
    if direct:
        g,_,base=geometry(b,x,ball)
        ref=np.load(HERE/f'ball_repair_{b}.npz')
        np.testing.assert_array_equal(base,ref['pc_unit'])
        k=g.astype(np.int32)
        for fam in PURE:
            old=base if fam!='mh' else ref['mh_unit']
            for m in ['unit',*rules]:
                count=Weight(q,m)
                if fam=='mh':
                    ids=gaussian(b,z,m,old[:100],count=count)
                else:
                    ids=cover(k,z,m,start=old[:100] if fam=='pc100' else (),count=count)
                if m=='unit':np.testing.assert_array_equal(ids,old)
                if fam!='pc':np.testing.assert_array_equal(ids[:100],old[:100])
                result[f'{fam}_{m}']=ids
                print(b,fam,m,len(np.setdiff1d(ids[:1400],old[:1400])),flush=True)
    else:
        k=make_kernel(b,x,ball,near,z)
        f=centered(x)
        old=parent(b)['instantf']
        for m in ['instantf',*rules]:
            ids=cover(k,z,m,count=Weight(q,m,z,f))
            if m=='instantf':np.testing.assert_array_equal(ids,old)
            result[m]=ids
            print(b,m,len(np.setdiff1d(ids[:1400],old[:1400])),flush=True)
    path=HERE/f'{prefix(direct,route)}_{b}.npz'
    if path.exists():
        with np.load(path) as saved:
            for key,arr in result.items():np.testing.assert_array_equal(saved[key],arr)
    else:np.savez_compressed(path,**result)


def prefix(direct=False,route=False):
    if route:return 'route_direct' if direct else 'route_weight'
    return 'peer_direct' if direct else 'peer_diversity'


def route_history(b,m):
    if m not in ['instantf',*PATH]:return past(b,m)
    return np.load(HERE/f'route_weight_{b}.npz')[m]


def history(b,m):
    if m not in ['instantf',*RULES]:return past(b,m)
    return np.load(HERE/f'peer_diversity_{b}.npz')[m]


def lock(direct=False,route=False):
    name=prefix(direct,route)
    rules=PATH if route else RULES
    records=[]
    for b in BANKS if direct else ALL:
        paths=np.load(HERE/f'{name}_{b}.npz')
        if direct:
            old=np.load(HERE/f'ball_repair_{b}.npz')
            np.testing.assert_array_equal(paths['q'],np.load(HERE/f'{prefix(False,route)}_{b}.npz')['q'])
        for fam in PURE if direct else ['shared']:
            ref=old['mh_unit' if fam=='mh' else 'pc_unit'] if direct else parent(b)['instantf']
            control='unit' if direct else 'instantf'
            for m in [control,*rules]:
                a=paths[f'{fam}_{m}' if direct else m]
                assert len(a)==len(np.unique(a))==2000 and a.min()>=0 and a.max()<len(paths['q'])
                if m==control:np.testing.assert_array_equal(a,ref)
                if fam in ('mh','pc100'):np.testing.assert_array_equal(a[:100],ref[:100])
                records.append(dict(bank=b,kernel=fam,method=m,order_digest=sha(a),
                                    changed=len(np.setdiff1d(a[:1400],ref[:1400])),
                                    q_sha256=hashlib.sha256(paths['q'].tobytes()).hexdigest()))
    blob=pd.DataFrame(records).to_csv(index=False).encode()
    p=HERE/f'{name}_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(name,hashlib.sha256(blob).hexdigest())


screen=ViewScreen('peer_diversity',['instantf',*RULES],history)


if __name__=='__main__':
    route=sys.argv[1]=='route'
    args=sys.argv[2:] if route else sys.argv[1:]
    task=args[0]
    if route:screen=ViewScreen('route_weight',['instantf',*PATH],route_history)
    if task in ('lock','valid','test'):
        lock(False,route)
        lock(True,route)
        if task!='lock':screen.run(task=='valid')
        if task=='test':report(screen)
    elif task=='direct':generate(args[1],True,route)
    elif task=='fit':screen.fit(args[1], *map(int,args[2:]))
    elif task=='mlp':screen.report()
    else:generate(task,route=route)
