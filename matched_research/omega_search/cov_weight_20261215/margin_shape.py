"""Apply one of two exact uniform-threshold probabilities to the existing margin."""
import hashlib
import sys
import numpy as np
import pandas as pd

from consensus import HERE, BANKS, Probe, make_kernel, cases, pilot, inputs, select, sha
from consensus_cpu import history as previous

ARMS=['both_tests','either_test']
BASE='consensus'


def shape(u,m):
    if m==BASE:return u
    if m=='both_tests':return u*u
    if m=='either_test':return u*(2-u)
    raise ValueError(m)


def history(b,c,m):
    if m not in ARMS:return previous(b,c,m)
    return np.load(HERE/f'margin_shape_{b}_{c}.npz')[m]


def build(b,c):
    import local_check
    local_check.torch.set_num_threads(1)
    assert b in BANKS and c in cases(b)
    x,_,_,e,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[e]
    k=make_kernel(b,x,frozen,near,z)
    original=previous(b,c,BASE)
    rows=[]
    saved={}
    for m in [BASE,*ARMS]:
        probe=Probe(b,x,raw,e,lambda idx:y[c][idx],z.shape[1])
        def weights(graph,ids,rule):
            u=probe.weights(BASE,ids)
            v=shape(u,m)
            probe.rows[-1]['mean_transformed']=v.mean()
            return v
        ids=select(k,z,'live_product',weights)
        assert len(ids)==len(np.unique(ids))==2000 and len(probe.rows)==19
        if m==BASE:np.testing.assert_array_equal(ids,original)
        np.testing.assert_array_equal(ids[:100],original[:100])
        np.testing.assert_array_equal(probe.observed,y[c][ids[:-100]])
        rows.extend(dict(r,bank=b,condition=c,method=m,order_digest=sha(ids),seed=0,
                         annotation_sha256=ann[c][1]) for r in probe.rows)
        saved[m]=ids
        print(b,c,m,'changed',len(np.setdiff1d(ids[:1400],original[:1400])),flush=True)
    path=HERE/f'margin_shape_{b}_{c}.npz'
    if path.exists():
        old=np.load(path)
        for m,a in saved.items():np.testing.assert_array_equal(a,old[m])
    else:np.savez_compressed(path,**saved)
    dest=path.with_suffix('.csv')
    blob=pd.DataFrame(rows).to_csv(index=False,float_format='%.9f').encode()
    if dest.exists():assert dest.read_bytes()==blob
    else:dest.write_bytes(blob)


def lock():
    t=pd.concat([pd.read_csv(HERE/f'margin_shape_{b}_{c}.csv') for b in BANKS for c in cases(b)])
    assert len(t)==285 and t.seed.eq(0).all()
    for (b,c),g in t.groupby(['bank','condition']):
        original=previous(b,c,BASE)
        assert g.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        first=g[g.budget.eq(100)]
        assert len(first)==3 and first.membership_key.nunique()==first.mean_uncertainty.nunique()==1
        for m,d in g.groupby('method'):
            a=np.load(HERE/f'margin_shape_{b}_{c}.npz')[m]
            if m==BASE:np.testing.assert_array_equal(a,original)
            assert len(np.unique(a))==len(a)==2000 and d.order_digest.eq(sha(a)).all()
            assert d.budget.tolist()==list(range(100,2000,100))
            np.testing.assert_array_equal(a[:100],original[:100])
    blob=t.to_csv(index=False,float_format='%.9f').encode()
    path=HERE/'margin_shape_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:build(*sys.argv[1:])
