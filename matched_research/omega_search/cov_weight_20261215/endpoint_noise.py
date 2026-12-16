"""Repeat the primary rule at the paired low and high symmetric rates."""
import hashlib
import sys
import numpy as np
import pandas as pd

from typing import NamedTuple
from types import ModuleType

import endpoint
import temporal
import class_rank
from scarce_noise import HERE,inputs,make_kernel,pilot,Probe,select,sha,BANKS,cases,STEPS,PAIR,KEY,CONTROLS,RATES,HUMAN,order
from class_report import comparisons

class Trial(NamedTuple):
    study: ModuleType
    method: str
    prefix: int

    @property
    def stem(self):
        return 'noisy_'+self.study.__name__


CENTER=Trial(endpoint,'shared_unc',100)
TWO_ROUND=Trial(temporal,'two_round',200)
CLASS_RANK=Trial(class_rank,'rank_only',100)


def parse_args(args):
    for trial in (TWO_ROUND, CLASS_RANK):
        if args[0]==trial.study.__name__:return trial,args[1:]
    return CENTER,args


def generate(b,c,trial=CENTER):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    assert b in BANKS and c in RATES
    x,_,_,eligible,y,ball,_,near,z,ann=inputs(b)
    if b!='imagenet50':
        human=trial.study.history(b,HUMAN,trial.method)
        old=pd.read_csv(HERE/(trial.study.__name__+'_trials.csv'))
        rows=old[old.bank.eq(b)&old.condition.eq(HUMAN)&old.method.eq(trial.method)]
        assert len(rows)==20 and rows.annotation_sha256.eq(ann[HUMAN][1]).all()
        for r in rows.itertuples():
            a=human[:r.budget]
            assert pilot.membership(eligible[a],y[HUMAN][a])==r.membership_key
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,ball,near,z)
    parent=order(b,c,'calibrated',eligible,y[c])
    cls={temporal:temporal.TemporalProbe, class_rank:class_rank.ClassProbe, endpoint:Probe}[trial.study]
    probe=cls(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
    def signal(graph,ids,unused):
        return probe.weights('calibrated' if trial==CENTER else trial.method,ids)
    projection=None if trial!=CENTER else lambda u:endpoint.factors(trial.method,u)
    a=select(k,z,'live_product',signal,limit=1400,endpoints=projection)
    assert len(a)==len(np.unique(a))==1400 and len(probe.rows)==13
    np.testing.assert_array_equal(probe.observed,y[c][a[:-100]])
    np.testing.assert_array_equal(a[:trial.prefix],parent[:trial.prefix])
    np.savez_compressed(HERE/f'{trial.stem}_{b}_{c}.npz',ids=a)
    pd.DataFrame(probe.rows).assign(bank=b,condition=c,method=trial.method,seed=0,
                        annotation_sha256=ann[c][1],order_digest=sha(a)).to_csv(
                        HERE/f'{trial.stem}_probe_{b}_{c}.csv',index=False,float_format='%.10f')
    print(b,c,'different labels',len(np.setdiff1d(a,parent)),flush=True)


def lock(trial=CENTER):
    t=pd.concat([pd.read_csv(HERE/f'{trial.stem}_probe_{b}_{c}.csv') for b in BANKS for c in RATES])
    assert len(t)==78 and t.seed.eq(0).all() and t.method.eq(trial.method).all()
    p=pd.read_csv(HERE/'noisy_share_lock.csv').query("method=='calibrated' and budget<=@trial.prefix")
    first=t[t.budget.le(trial.prefix)].merge(p,on=KEY+['membership_key','annotation_sha256','seed'],validate='one_to_one')
    assert len(first)==6*(trial.prefix//100) and first.temperature_x.eq(first.temperature_y).all()
    np.testing.assert_allclose(first.mean_uncertainty_x,first.mean_uncertainty_y,atol=1.e-9)
    for (b,c),g in t.groupby(KEY[:2]):
        a=np.load(HERE/f'{trial.stem}_{b}_{c}.npz')['ids']
        assert len(np.unique(a))==len(a)==1400 and g.order_digest.eq(sha(a)).all()
        assert g.budget.tolist()==list(range(100,1400,100))
        assert g.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
    blob=t.to_csv(index=False,float_format='%.10f').encode()
    p=HERE/f'{trial.stem}_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    trial,args=parse_args(sys.argv[1:])
    if args==['lock']:lock(trial)
    else:generate(*args,trial=trial)
