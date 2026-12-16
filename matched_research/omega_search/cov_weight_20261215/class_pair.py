"""A fixed class-pair overlap coefficient for the existing support discount."""
import sys
import hashlib
import numpy as np
import pandas as pd
from consensus import Probe,HERE,BANKS,cases,pilot,inputs,make_kernel,sha,select
from consensus_cpu import history as control

RULES=['pair','winner']


class PairProbe(Probe):
    runner=True


class Overlap:
    def __init__(self,probe,method):
        assert method in RULES
        self.probe=probe
        self.method=method

    def coefficient(self,i):
        a,b=self.probe.leader,self.probe.rival
        aa=a==a[i]
        if self.method=='winner':return aa
        score=aa.astype(np.int8)+(b==b[i])-(a==b[i])-(b==a[i])
        return np.square(score)*.25

    def rebuild(self,z,ids):
        # Pairs sharing exactly one class contribute 1/4. An exact match appears
        # twice across the two class groups and gets the remaining 1/2 below.
        a,b=self.probe.leader,self.probe.rival
        out=np.zeros(len(z))
        def add(group,factor):
            for g in np.unique(group[ids]):
                selected=ids[group[ids]==g]
                targets=np.flatnonzero(group==g)
                out[targets]+=factor*np.square(z[targets]@z[selected].T).sum(axis=1)
        if self.method=='winner':
            add(a,1.)
        else:
            for g in np.union1d(a[ids],b[ids]):
                selected=ids[(a[ids]==g)|(b[ids]==g)]
                targets=np.flatnonzero((a==g)|(b==g))
                out[targets]+=.25*np.square(z[targets]@z[selected].T).sum(axis=1)
            add(np.minimum(a,b)*(1+max(a.max(),b.max()))+np.maximum(a,b),.5)
        return out


def generate(b,c,methods):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    noisy=c in ('sym20','sym50')
    assert b in BANKS and (c in cases(b) or noisy)
    stem,limit=('noisy_pair',1400) if noisy else ('class_pair',2000)
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    if noisy:
        from scarce_noise import order
        parent=order(b,c,'calibrated',eligible,y[c])
        if b!='imagenet50':
            h=pd.read_csv(HERE/'class_pair_trials.csv')
            for m in methods:
                v=h[h.bank.eq(b)&h.condition.eq('cifar100n')&h.method.eq(m)&h.budget.eq(limit)].iloc[0]
                idx=history(b,'cifar100n',m)[:limit]
                assert v.annotation_sha256==ann['cifar100n'][1]
                assert v.membership_key==pilot.membership(eligible[idx],y['cifar100n'][idx])
    else:
        parent=control(b,c,'calibrated')
    for rule in methods:
        probe=PairProbe(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        def signal(graph,ids,unused):
            u=probe.weights('calibrated',ids)
            probe.rows[-1].update(leader_digest=sha(probe.leader),rival_digest=sha(probe.rival))
            return u
        a=select(k,z,'live_product',signal,overlap=Overlap(probe,rule),limit=limit)
        assert len(a)==len(np.unique(a))==limit and len(probe.rows)==limit//100-1
        np.testing.assert_array_equal(probe.observed,y[c][a[:-100]])
        np.testing.assert_array_equal(a[:100],parent[:100])
        np.savez_compressed(HERE/f'{stem}_{b}_{c}_{rule}.npz',ids=a)
        t=pd.DataFrame(probe.rows).assign(bank=b,condition=c,method=rule,seed=0,
                         annotation_sha256=ann[c][1],order_digest=sha(a))
        t.to_csv(HERE/f'{stem}_probe_{b}_{c}_{rule}.csv',index=False,float_format='%.10f')
        print(b,c,rule,len(np.setdiff1d(a[:1400],parent[:1400])),flush=True)


def lock():
    p=pd.concat([pd.read_csv(HERE/f'class_pair_probe_{b}_{c}_{m}.csv')
                 for b in BANKS for c in cases(b) for m in RULES],ignore_index=True)
    assert len(p)==190 and p.seed.eq(0).all()
    t=pd.read_csv(HERE/'consensus_lock.csv')
    for (b,c,m),v in p.groupby(['bank','condition','method']):
        a=np.load(HERE/f'class_pair_{b}_{c}_{m}.npz')['ids']
        assert v.order_digest.eq(sha(a)).all() and len(np.unique(a))==len(a)==2000
        assert v.budget.tolist()==list(range(100,2000,100))
        assert v.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        r=t[t.bank.eq(b)&t.condition.eq(c)&t.method.eq('calibrated')&t.budget.eq(100)].iloc[0]
        assert r.membership_key==v.iloc[0].membership_key and r.temperature==v.iloc[0].temperature
        np.testing.assert_allclose(r.mean_uncertainty,v.iloc[0].mean_uncertainty,atol=1e-8)
    assert p[p.budget.eq(100)].groupby(['bank','condition'])[['leader_digest','rival_digest']].nunique().eq(1).all().all()
    blob=p.to_csv(index=False,float_format='%.10f').encode()
    file=HERE/'class_pair_lock.csv'
    if file.exists():assert file.read_bytes()==blob
    else:file.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,c,m):
    f=pd.read_csv(HERE/'class_pair_lock.csv')
    pin=f[f.bank.eq(b)&f.condition.eq(c)&f.method.eq(m)]
    a=np.load(HERE/f'class_pair_{b}_{c}_{m}.npz')['ids']
    assert len(pin)==19 and pin.order_digest.eq(sha(a)).all()
    return a


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(*sys.argv[1:3],sys.argv[3:] or RULES)
