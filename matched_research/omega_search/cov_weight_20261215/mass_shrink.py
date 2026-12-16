"""A graph-wide participation ratio and two one-sided controls."""
import hashlib
import sys
import numpy as np
import pandas as pd
import mass_balance as mb

from mass_balance import HERE,ALL,BANKS,pilot,inputs,make_kernel,sha,immediate,normalizer
NEW=['dimension','narrow','broad']


def multiplier(e,m):
    assert np.isfinite(e).all() and e.min()>0
    if m=='dimension':
        rho=min(1.,1/e.mean())
        return 1-rho+rho/e
    if m=='narrow':return np.maximum(1.,1/e)
    if m=='broad':return np.minimum(1.,1/e)
    raise ValueError(m)


def generate(b):
    assert b in ALL
    x,_,_,_,y,ball,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,ball,near,z)
    z=np.ascontiguousarray(z,dtype=float)
    n,c=z.shape
    e=mb.product(z,np.ones(n))*(c/n)
    rho=1/e.mean()
    lam=np.linalg.eigvalsh(z.T@z)
    np.testing.assert_allclose(c*rho,np.square(lam.sum())/np.square(lam).sum(),rtol=1.e-6)
    assert 0<rho<=1+1.e-6
    paths={}
    records=[]
    old=mb.history(b,'now3')
    np.testing.assert_array_equal(old,immediate(k,z))
    for m in NEW:
        f=multiplier(e,m)
        a=immediate(k,z,source_scale=f)
        assert len(a)==len(np.unique(a))==2000 and a[0]==old[0]
        paths[m]=a
        changes=len(np.setdiff1d(a[:1400],old[:1400]))
        records.append(dict(bank=b,method=m,order_digest=sha(a),rho=rho,dimension=c*rho,
                            min_factor=f.min(),max_factor=f.max(),changed=changes))
        print(b,m,round(rho,4),changes,flush=True)
    np.savez_compressed(HERE/f'mass_shrink_{b}.npz',**paths)
    pd.DataFrame(records).to_csv(HERE/f'mass_shrink_{b}.csv',index=False,float_format='%.12f')


def lock():
    t=pd.concat([pd.read_csv(HERE/f'mass_shrink_{b}.csv') for b in ALL],ignore_index=True)
    assert len(t)==15 and not t.duplicated(['bank','method']).any()
    for a in t.itertuples():
        order=np.load(HERE/f'mass_shrink_{a.bank}.npz')[a.method]
        assert sha(order)==a.order_digest and len(np.unique(order))==len(order)==2000
        assert a.changed>0 and a.min_factor>0 and 0<a.rho<=1
    blob=t.to_csv(index=False,float_format='%.12f').encode()
    path=HERE/'mass_shrink_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,m):
    if m not in NEW:return mb.history(b,m)
    pins=pd.read_csv(HERE/'mass_shrink_lock.csv')
    a=np.load(HERE/f'mass_shrink_{b}.npz')[m]
    assert pins[pins.bank.eq(b)&pins.method.eq(m)].order_digest.item()==sha(a)
    return a

screen=mb.Screen('mass_shrink',NEW,history)

if __name__=='__main__':
    task=sys.argv[1]
    if task=='lock':lock()
    elif task=='valid':screen.run(True)
    elif task=='test':screen.run(False)
    elif task=='mlp':screen.report()
    elif task=='fit':screen.fit(sys.argv[2],*map(int,sys.argv[3:]))
    else:generate(task)
