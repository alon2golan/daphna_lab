"""Change the support weight only, using the exact angular bucket probability."""
import sys
import hashlib
import numpy as np
import pandas as pd
from evidence import BANKS, HERE, inputs, make_kernel, centered, sha, pilot, cases
from immediate import immediate
from grid_validation import validation

METHODS = ['angular','excess','twoview','positive']
EXTRA = ['barlow','moco']


def collision(a,h):
    return (1-np.arccos(np.clip(a,-1,1))/np.pi)**h


def kernel(m,classes):
    h = int(np.ceil(np.log2(classes)))
    def f(a,b=None):
        if m=='positive':
            return np.square(np.maximum(a,0))
        v = collision(a,h)
        if m=='angular':
            return v
        if m=='excess':
            return np.maximum(0,v-2.**(-h))/(1-2.**(-h))
        if m=='twoview':
            return (v+collision(b,h))/2
        raise ValueError(m)
    return f


def parent(b):
    return dict(now3=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar'],
                instantf=np.load(HERE/f'vote_online_{b}.npz')['ids'])


def generate(b):
    x,_,_,_,y,frozen,_,near,z,_ = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    refs=parent(b)
    paths={}
    for m in METHODS:
        f=centered(x) if m=='twoview' else None
        a=immediate(k,z,features=f,similarity=kernel(m,z.shape[1]))
        assert a[0]==refs['now3'][0] and len(np.unique(a))==len(a)==2000
        paths[m]=a
        print(b,m,len(np.setdiff1d(a[:1400],refs['now3'][:1400])),flush=True)
    np.savez_compressed(HERE/f'angular_orders_{b}.npz',**paths)


def lock(banks=BANKS,stem='angular'):
    rows=[]
    for b in banks:
        with np.load(HERE/f'angular_orders_{b}.npz') as data:
            assert set(METHODS)==set(data.files)
            for m in METHODS:
                rows.append(dict(bank=b,method=m,order_digest=sha(data[m])))
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    p=HERE/f'{stem}_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print('locked',len(rows),hashlib.sha256(blob).hexdigest())


def orders(b):
    stem='angular_extra' if b in EXTRA else 'angular'
    pins = pd.read_csv(HERE/f'{stem}_lock.csv').set_index(['bank','method'])
    with np.load(HERE/f'angular_orders_{b}.npz') as saved:
        out={m:saved[m] for m in METHODS}
    for m,a in out.items():
        assert pins.loc[b,m].order_digest==sha(a)
    return out


def check(b):
    x,_,_,eligible,y,_,_,_,z,ann=inputs(b)
    val,truth=validation(b,eligible)
    rows=[]
    for m,a in {**orders(b),**parent(b)}.items():
        sim = val@x[a[:1400]].T
        for c in cases(b):
            for n in range(100,1401,100):
                ids=a[:n]
                sums=np.zeros((z.shape[1],x.shape[1]),x.dtype)
                np.add.at(sums,y[c][ids],x[ids])
                logits=val@pilot.unit(sums).T
                logits[:,np.linalg.norm(sums,axis=1)==0]=-np.inf
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,
                         annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[ids],y[c][ids]),
                         one_nn=100*np.mean(y[c][ids[sim[:,:n].argmax(1)]]==truth),
                         prototype=100*np.mean(logits.argmax(1)==truth)))
    pd.DataFrame(rows).to_csv(HERE/f'angular_validation_{b}.csv',index=False,float_format='%.8f')


def winner(show=False):
    v=pd.concat([pd.read_csv(HERE/f'angular_validation_{b}.csv') for b in BANKS])
    assert len(v)==420
    t=v[v.condition.eq('clean')]
    p=t.groupby(['bank','method'])[['one_nn','prototype']].mean().mean(axis=1).unstack()
    d=p.sub(p.now3,axis=0)
    w=d[METHODS[:3]].min().idxmax()
    if show:
        print(d.round(3),w)
    return w


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='lock':lock()
        elif arg=='lock_extra':lock(EXTRA,'angular_extra')
        elif arg=='rank':winner(True)
        elif arg.startswith('valid_'):check(arg[6:])
        else:
            assert arg in BANKS+EXTRA
            generate(arg)
