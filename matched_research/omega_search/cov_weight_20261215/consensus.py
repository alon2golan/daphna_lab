"""A calibrated uncertainty multiplier on immediate shared coverage, with one agreement test."""
import hashlib
import inspect
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from supported_votes import BANKS,HERE,inputs,make_kernel,select,cases,pilot,sha

METHODS=['calibrated','consensus']
STORE=Path('/private/tmp/consensus-cov-20261216')
PIN='048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc'
STUDY_PIN='615e421da57ca9e4eb56fa4295f22ce9321ba6ae3a54746f619ed2933f75659a'


def portable(runner=False):
    """Use the original probabilities on CPU and optionally expose the second class."""
    import local_check
    from vast_noisy.herding20261119 import evaluate as e
    assert pilot.digest(Path(e.__file__))==PIN
    assert pilot.digest(Path(e.study.__file__))==STUDY_PIN
    code=inspect.getsource(e.calibrated_margin)
    assert code.count('"cuda"')==2 and code.count('return weights, dict(')==1
    extra='rival=np.argsort(-probabilities,axis=1,kind="stable")[:,1], ' if runner else ''
    code=code.replace('"cuda"','"cpu"').replace('return weights, dict(',
        'return weights, dict(leader=probabilities.argmax(axis=1), '+extra)
    env=dict(e.__dict__)
    env['logits']=lambda model,x:e.logits(model,x,device='cpu')
    exec(compile(code,e.__file__,'exec'),env)
    return env['calibrated_margin']


def multiplier(method,margin,leader,label):
    if method=='calibrated':
        return margin.copy()
    if method=='consensus':
        return np.where(leader==label,margin,1.)
    raise ValueError(method)


class Probe:
    runner=False

    def __init__(self,b,x,raw,eligible,ask,classes):
        import local_check
        self.b,self.x,self.raw,self.eligible,self.ask=b,x,raw,eligible,ask
        self.fit=portable(self.runner)
        self.unit=local_check.adapters.unit_features(raw)
        np.testing.assert_allclose(self.x,self.unit,rtol=2e-5,atol=2e-6)
        self.cfg=local_check.adapters.configuration(epochs=300,seed=0,workers=0)
        self.cfg.defrost()
        self.cfg.MODEL.NUM_CLASSES=classes
        self.cfg.MODEL.FEATURE_DIM=x.shape[1]
        self.observed=np.empty(0,np.int64)
        self.last=np.empty(0,np.int64)
        self.nearest=np.zeros(len(x),int)
        self.best=np.full(len(x),-np.inf)
        self.rows=[]

    def predict(self,ids):
        key=pilot.membership(self.eligible[ids],self.observed)
        path=STORE/self.b/(key+('_pair.npz' if self.runner else '.npz'))
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with tempfile.TemporaryDirectory() as tmp:
                m,info=self.fit(self.raw,self.unit,ids,self.observed,self.cfg,Path(tmp)/'calibration')
            fit,cal=info['calibration_fit_local_rows'],info['calibration_validation_local_rows']
            assert len(cal)==len(ids)//5 and not np.intersect1d(fit,cal).size
            np.testing.assert_array_equal(np.sort(np.r_[fit,cal]),np.sort(ids))
            with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:
                np.savez_compressed(f,margin=m,leader=info['leader'],ids=ids,observed=self.observed,
                            temp=info['temperature'],ece=info['validation_ece'],pin=PIN,
                            **({'rival':info['rival']} if self.runner else {}))
            Path(f.name).replace(path)
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache['ids'],ids)
            np.testing.assert_array_equal(cache['observed'],self.observed)
            assert str(cache['pin'])==PIN
            if self.runner:
                self.leader,self.rival=cache['leader'],cache['rival']
                assert np.all(self.leader!=self.rival)
                if len(ids)==100 and (STORE/self.b/(key+'.npz')).exists():
                    with np.load(STORE/self.b/(key+'.npz')) as original:
                        for col in ('margin','leader','temp','ece','ids','observed'):
                            np.testing.assert_array_equal(cache[col],original[col])
            return cache['margin'],cache['leader'],float(cache['temp']),float(cache['ece']),key

    def weights(self,method,ids):
        n=len(self.last)
        np.testing.assert_array_equal(ids[:n],self.last)
        new=ids[n:]
        assert len(new)==100 and len(np.unique(ids))==len(ids)
        self.observed=np.r_[self.observed,self.ask(new)]
        self.last=ids.copy()
        sim=self.x@self.x[new].T
        k=sim.argmax(1)
        v=sim[np.arange(len(self.x)),k]
        self.nearest=np.where(v>self.best,n+k,self.nearest)
        self.best=np.maximum(v,self.best)
        margin,leader,temp,ece,key=self.predict(ids)
        actual=self.observed[self.nearest]
        assert leader.shape==actual.shape==margin.shape and np.all((0<=margin)&(margin<=1))
        w=multiplier(method,margin,leader,actual)
        self.rows.append(dict(budget=len(ids),membership_key=key,temperature=temp,ece=ece,
                         disagreement=np.mean(actual!=leader),mean_uncertainty=w.mean(),mean_margin_uncertainty=margin.mean()))
        print(self.b,method,len(ids),round(temp,3),round(w.mean(),4),flush=True)
        return w


def generate(b,c):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    assert b in BANKS and c in cases(b)
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    start=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar'][:100]
    rows=[]
    for m in METHODS:
        probe=Probe(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        ids=select(k,z,'live_product',lambda graph,ids,rule:probe.weights(m,ids))
        assert len(ids)==len(np.unique(ids))==2000
        np.testing.assert_array_equal(ids[:100],start)
        np.testing.assert_array_equal(probe.observed,y[c][ids[:-100]])
        assert len(probe.rows)==19
        rows.extend(dict(r,bank=b,condition=c,seed=0,method=m,annotation_sha256=ann[c][1],
                         order_digest=sha(ids)) for r in probe.rows)
        np.savez_compressed(HERE/f'consensus_order_{b}_{c}_{m}.npz',ids=ids)
        pd.DataFrame(rows).to_csv(HERE/f'consensus_probe_{b}_{c}.csv',index=False,float_format='%.9f')


def lock():
    t=pd.concat([pd.read_csv(HERE/f'consensus_probe_{b}_{c}.csv') for b in BANKS for c in cases(b)])
    assert len(t)==190 and t.seed.eq(0).all()
    assert t.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    for (b,c,m),g in t.groupby(['bank','condition','method']):
        a=np.load(HERE/f'consensus_order_{b}_{c}_{m}.npz')['ids']
        assert g.order_digest.eq(sha(a)).all() and g.budget.tolist()==list(range(100,2000,100))
        assert len(a)==len(np.unique(a))==2000
    for _,g in t[t.budget.eq(100)].groupby(['bank','condition']):
        assert len(g)==2 and g.membership_key.nunique()==g.temperature.nunique()==1
        assert g.mean_margin_uncertainty.nunique()==g.disagreement.nunique()==1
    blob=t.to_csv(index=False,float_format='%.9f').encode()
    p=HERE/'consensus_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print('Locked',len(t),hashlib.sha256(blob).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:generate(*sys.argv[1:])
