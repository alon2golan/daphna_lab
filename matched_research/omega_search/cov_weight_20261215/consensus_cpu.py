"""Strict CPU retraining of the original released controls plus the two new candidates."""
import sys
import numpy as np
import pandas as pd

from consensus import HERE,BANKS,METHODS,sha,cases,pilot
from transfer_cpu_report import PAIR
from noise_report import KEY

RELEASE='published'
STEPS=list(range(100,1401,100))


def reference(b):
    root=HERE.parent
    if b=='byol':
        d=pd.read_csv(root/'adaptive_coverage/published_uherding/accuracy.csv').assign(bank=b)
    else:
        d=pd.read_csv(root/'graph_variance_weight_20261211/released_controls/accuracy.csv')
        d=d[d.bank.eq(b)]
    d=d[d.condition.isin(cases(b))&d.budget.isin(STEPS)]
    assert len(d)==len(cases(b))*14 and d.seed.eq(0).all() and not d.duplicated(KEY).any()
    return d.assign(method=RELEASE)


def published(b,c,eligible,v):
    p=HERE.parent/f'transfer_uncertainty_20261212/released/{b}/evaluation/orders/{c}/paired_margin.npz'
    with np.load(p) as data:
        a=data['local']
        assert len(a)==len(np.unique(a))==1400 and a.min()>=0 and a.max()<len(eligible)
        np.testing.assert_array_equal(data['rows'],eligible[a])
        np.testing.assert_array_equal(data['known'],v[a])
    d=reference(b)
    r=d[d.condition.eq(c)]
    assert r.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
    for rec in r.itertuples():
        s=a[:rec.budget]
        assert pilot.membership(eligible[s],v[s])==rec.membership_key
    return a


def history(b,c,m):
    p=pd.read_csv(HERE/'consensus_lock.csv')
    r=p[p.bank.eq(b)&p.condition.eq(c)&p.method.eq(m)]
    with np.load(HERE/f'consensus_order_{b}_{c}_{m}.npz') as file:a=file['ids']
    assert len(r)==19 and r.order_digest.eq(sha(a)).all()
    assert r.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
    return a


def fit(b,m,shard,total):
    import local_check
    local_check.torch.set_num_threads(1)
    assert m in [RELEASE,*METHODS] and b in BANKS and 0<=shard<total
    def select(bank,c,name,n,eligible,v):
        return (published(b,c,eligible,v) if m==RELEASE else history(b,c,m))[:n]
    local_check.run(b,cases(b),[f'consensus_{m}_{shard}'],STEPS[shard::total],external=select)


def read(m):
    fits=pd.concat([pd.read_csv(p) for b in BANKS for p in
                    (HERE/b/'human_cpu').glob(f'*_consensus_{m}_*.csv')],ignore_index=True)
    fits['method']=m
    if m==RELEASE:
        t=pd.concat([reference(b) for b in BANKS])
    else:
        t=pd.read_csv(HERE/'consensus_trials.csv')
        t=t[t.method.eq(m)]
    paired=fits.merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(paired)==len(fits)==70 and paired.groupby(KEY[:2]).size().eq(14).all()
    assert paired.cpu_mlp.between(0,100).all()
    return paired


def report():
    t=pd.concat([read(m) for m in [RELEASE,*METHODS]],ignore_index=True)
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    t.to_csv(HERE/'consensus_mlp.csv',index=False,float_format='%.7f')


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(*sys.argv[1:3],*map(int,sys.argv[3:]))
