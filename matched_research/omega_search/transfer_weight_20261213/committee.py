"""Uncertainty from two acquisition fits with disjoint calibration sets."""
import hashlib
from pathlib import Path
import random
import sys
import tempfile
import numpy as np

from multiclass import adjusted

KINDS=("crossfit","meanrest","meanmargin")


def jobs():
    for kernel in ("max","release","pc"):
        for kind in KINDS:
            yield "imagenet50","clean",kind+"_"+kernel


def second_fold(n,fit,held):
    """Only the indices change. Feed the stock splitter its usual sorted order."""
    order=np.random.default_rng(0).permutation(n)
    cut=n//5
    assert n>=100 and n%100==0
    np.testing.assert_array_equal(fit,np.sort(order[cut:]))
    np.testing.assert_array_equal(held,np.sort(order[:cut]))
    val=np.sort(order[cut:2*cut])
    perm=np.empty(n,dtype=np.int64)
    perm[held]=val
    perm[fit]=np.setdiff1d(np.arange(n),val)
    assert len(np.unique(perm))==n and not np.intersect1d(held,val).size
    np.testing.assert_array_equal(np.union1d(fit,perm[fit]),np.arange(n))
    return perm


def additional(evaluate,fit,raw,unit,ids,known,cfg):
    """The extra fit cannot perturb the first fit, candidate stream or evaluation."""
    import torch
    train,val=evaluate.study.calibration_split(len(ids))
    perm=second_fold(len(ids),train,val)
    outer=np.random.get_state(),random.getstate()
    try:
        with tempfile.TemporaryDirectory() as d, torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            dst=Path(d)/"extra"
            q,_,info=fit(raw,unit,ids[perm],known[perm],cfg,dst)
            checkpoint=torch.load(dst/"best.pt",weights_only=True,map_location="cpu")
            assert checkpoint["trained_epochs"]==300 and checkpoint["seed"]==cfg.RNG_SEED
            assert 0<float(info["temperature"])
            np.testing.assert_array_equal(info["calibration_validation_local_rows"],ids[perm[val]])
            np.testing.assert_array_equal(info["calibration_fit_local_rows"],ids[perm[train]])
            assert not np.intersect1d(ids[val],ids[perm[val]]).size
            def key(a):return hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
            return q,dict(first_holdout=key(ids[val]),second_holdout=key(ids[perm[val]]),
                holdout_size=len(val),two_fits=True,second_seed=int(cfg.RNG_SEED),
                second_temperature=float(info["temperature"]),
                second_predictions=hashlib.sha256(q.astype("<f8").tobytes()).hexdigest())
    finally:
        np.random.set_state(outer[0])
        random.setstate(outer[1])


def capture(original,policy):
    def factory(evaluate):
        ordinary=original(evaluate)
        def both(raw,unit,ids,known,cfg,dst):
            result=ordinary(raw,unit,ids,known,cfg,dst)
            policy.additional=additional(evaluate,ordinary,raw,unit,ids,known,cfg)
            return result
        return both
    return factory


def release_predictions(lab,job,ids,y):
    from pathlib import Path
    path=Path(__file__).resolve().parent.parent/"class_mass_transport_20261212/mass_projection.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="56bfe9a039124e588b091a9c16cbd0186577151b9029a8fc300d5f23c80a4012"
    import importlib.util
    spec=importlib.util.spec_from_file_location("committee_original",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ev=lab.worker.evaluate
    return additional(ev,mod.native_posterior(ev),job.x,job.unit,ids,y,job.cfg)


def weigh(p,second,kind):
    """Cross-model probability of disagreeing about the pooled leading class."""
    q,meta=second
    assert p.shape==q.shape and kind in KINDS
    if kind=="meanmargin":
        m=np.partition(.5*(p+q),-2,axis=1)
        result=1.-(m[:,-1]-m[:,-2])
        return result,dict(meta,mean_margin_weight=float(result.mean()))
    z,t=adjusted(p),adjusted(q)
    avg=.5*(z+t)
    leader=avg.max(axis=1)
    top=avg==leader[:,None]
    # Average over tied leaders to avoid depending on label IDs.
    bonus=.5*np.sum(top*(z-t)**2,axis=1)/top.sum(axis=1)
    within=2*leader*(1-leader)
    w=within+bonus if kind=="crossfit" else within
    assert np.isfinite(w).all() and w.min()>=-1.e-10 and w.max()<=1+1.e-10
    return np.clip(w,0.,1.),dict(meta,mean_disagreement_bonus=float(bonus.mean()),mean_ordinary=float(within.mean()))


def check():
    from multiclass import weigh as single
    for n in range(100,1400,100):
        seq=np.random.default_rng(0).permutation(n)
        fit,held=np.sort(seq[n//5:]),np.sort(seq[:n//5])
        perm=second_fold(n,fit,held)
        assert len(np.intersect1d(perm[fit],fit))==3*n//5
        assert np.all(np.diff(perm[fit])>0) and np.all(np.diff(perm[held])>0)
    gen=np.random.default_rng(2499)
    for c in (3,50,100):
        p=gen.dirichlet(np.ones(c)*.25,100)
        q=gen.dirichlet(np.ones(c)*.25,100)
        z,t=adjusted(p),adjusted(q)
        j=np.arange(len(p))
        a=np.argmax(z+t,axis=1)
        expected=z[j,a]*(1-t[j,a])+t[j,a]*(1-z[j,a])
        np.testing.assert_allclose(weigh(p,(q,{}),"crossfit")[0],expected,atol=1.e-12)
        for method in KINDS:
            x=weigh(p,(q,{}),method)[0]
            np.testing.assert_allclose(x,weigh(q,(p,{}),method)[0],atol=1.e-14)
            np.testing.assert_allclose(x,weigh(p[:,::-1],(q[:,::-1],{}),method)[0],atol=1.e-13)
            if method!="meanmargin":
                np.testing.assert_allclose(weigh(p,(p,{}),method)[0],single(p,"rest")[0],atol=1.e-14)
        assert (weigh(p,(q,{}),"crossfit")[0]>=weigh(p,(q,{}),"meanrest")[0]).all()
    p,q=np.eye(5),np.roll(np.eye(5),1,axis=1)
    np.testing.assert_allclose(weigh(p,(q,{}),"crossfit")[0],1.)
    np.testing.assert_allclose(weigh(p,(q,{}),"meanrest")[0],.5)
    assert len(set(jobs()))==9


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for row in jobs():print(*row)
    else:
        from vote import run
        run(int(sys.argv[1]),group="committee")
