"""Use original acquisition kernels, calibration and untouched downstream training."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from regret import score,check,ARMS

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
MASS=P/'class_mass_transport_20261212'
EVAL=P/'graph_variance_weight_20261211'
PC=P/'cifar100_probcover_all_20261202/run.py'
NEAR={'simclr':'b0b1091e9b9aa94fb59ae83b6a638a142c88f625ff3c5fdf20f23509e74ac7a4',
      'byol':'9596aab84159cd19467093d47064f5ce85a0f9a4eb5523790606a16d4315bec4',
      'imagenet50':'7f62eca644252292886ba85656f1304823232d9561622d028101c483857ccc56'}
sys.path[:]=[str(MASS)]+[v for v in sys.path if Path(v).resolve()!=ROOT]
import run_mass as base
from run_mass import worker,grid,t,Continuation,write_csv,membership,native_posterior,neighbors

def load(path,key,pin):
    assert t.sha(path)==pin,path
    spec=importlib.util.spec_from_file_location(key,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def geometry(bank,src,view,eligible,scope,external=None):
    path=P/'directional_label_weight_20261212'/bank
    geom=t.read(path/'geometry.json')
    assert geom['radius']==.65 and geom['eligible_sha256']==t.sha(src/'inputs/eligible.npy')
    assert t.sha(path/'starts.npz')==geom['saved']['starts.npz']
    with np.load(path/'starts.npz') as archive:
        ids=archive[scope].copy()
    near=P/'npc_region_agreement_20261212'/bank/'neighbors.npy'
    assert t.sha(near)==NEAR[bank]
    nn=np.load(near)
    assert nn.shape==(len(eligible),13) and not (nn==np.arange(len(nn))[:,None]).any()
    embed=None
    if external is None or getattr(external,'needs_teacher',False):
        proto=P/'prototype_maxherding_20261211'/bank/'geometry' if bank=='imagenet50' else P/'prototype_transfer_20261211/confirmation'/bank/'geometry'
        assert t.sha(proto/'local_train.npy')==t.read(proto/'manifest.json')['files']['local_train.npy']
        embed=np.load(proto/'local_train.npy',mmap_mode='r')
        assert len(embed)==len(nn)
    if scope=='max':
        cache=P/'cifar100_broadcast_margin_20261129/sparse/cache' if bank=='byol' else src/'geometry/cache'
        state=Continuation(cache)
        if external is not None:
            external.setup_max(state,nn)
        np.testing.assert_array_equal(np.load(cache/'first.npy'),ids)
        def select(hist,w,old):
            control=base.raw_state(state).query(old)[0]
            return state.query(w)[0],control
        def restore(extra):
            for row in extra:state.add(row)
    else:
        pc=load(PC,'original_probcover','1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17')
        original,weighted=pc.selectors()
        assert t.sha(path/'ball_edges.npy')==geom['saved']['ball_edges.npy']
        edges=np.load(path/'ball_edges.npy',mmap_mode='r')
        if hasattr(external,'ball_geometry'):
            ids,edges=external.ball_geometry(eligible,nn)
        ones=np.ones(len(eligible))
        if external is not None:
            weighted=external.setup(pc,edges,nn)
        for fn in (None,weighted):
            np.testing.assert_array_equal(pc.query(original,fn,edges,np.empty(0,int),ones),ids)
        def select(hist,w,old):
            parent=pc.query(original,None,edges,hist,ones)
            pick=pc.query(original,weighted,edges,hist,w)
            return np.asarray(pick),np.asarray(parent)
        def restore(extra):pass
    return ids,nn,embed,select,restore


def acquire(bank,case,arm,external=None):
    t.CASES=base.CASES
    _,src,view,eligible,ann,observed,truth=t.archive(bank)
    raw=np.load(view/'train_features.npy',mmap_mode='r')
    unit=worker.a.unit_features(raw)
    pred=t.original(False)['predict'] if external is None or getattr(external,'needs_teacher',False) else None
    base.use_copied_inputs(worker.evaluate.inputs)
    cfg=grid.config() if bank=='imagenet50' else worker.load_data(src,worker.checked_plan(src))[2]
    assert (cfg.RNG_SEED,cfg.OPTIM.MAX_EPOCH,cfg.MODEL.NUM_CLASSES)==(0,300,50 if bank=='imagenet50' else 100)
    posterior=native_posterior(worker.evaluate)
    source,pin=ann[case]
    out=ROOT/bank
    work=out/'rounds'/case/arm
    work.mkdir(exist_ok=True,parents=True)
    link=out/'evaluation_manifest.json'
    meta=t.read(link)
    assert meta['annotations'][case][1]==pin and meta['feature_sha256']==t.sha(view/'train_features.npy')
    scope=arm.split('_')[1]
    ids,nn,embed,select,restore=geometry(bank,src,view,eligible,scope,external)
    labeler=worker.AcquiredOracle(source,eligible,pin)
    known=labeler.query(eligible[ids])
    for b in range(100,1400,100):
        assert len(ids)==len(set(ids))==b
        path=work/f'{b:04d}.npz'
        record=work/f'{b:04d}.json'
        if path.exists() and record.exists():
            with np.load(path) as h:
                np.testing.assert_array_equal(ids,h['input'])
                extra=h['selected']
                restore(extra)
                y=labeler.query(eligible[extra])
                np.testing.assert_array_equal(y,h['observed'])
        else:
            with tempfile.TemporaryDirectory() as scratch:
                f=Path(scratch)/'head'
                p,margin,info=posterior(raw,unit,ids,known,cfg,f)
                digest=t.sha(f/'best.pt')
            if external is None:
                teacher=pred(embed,embed,ids,known)
                w,mode=score(p,teacher[nn],arm)
                diagnostics={'mean_vote_share':float(mode.mean())}
            elif getattr(external,'needs_teacher',False):
                w,diagnostics=external.score(p,margin,ids,arm,pred(embed,embed,ids,known)[nn])
            else:
                w,diagnostics=external.score(p,margin,ids,arm)
            unused=np.ones(len(w),bool)
            unused[ids]=False
            fallback=not np.any(w[unused]>1.e-12)
            if fallback:w=margin.copy() if scope=='max' else np.ones(len(p))
            extra,control=select(ids,w,margin)
            assert len(extra)==len(np.unique(extra))==100 and not np.intersect1d(extra,ids).size
            y=labeler.query(eligible[extra])
            worker.study.save_npz(path,input=ids,selected=extra,observed=y,raw_same_history=control)
            base.save(record,dict(bank=bank,condition=case,method=arm,budget=b+100,annotation_sha256=pin,
                membership_key=membership(eligible[np.r_[ids,extra]],np.r_[known,y]),mlp_sha256=digest,
                temperature=float(info['temperature']),fallback=fallback,**diagnostics,
                mean_weight=float(w.mean()),common_selections=int(len(np.intersect1d(control,extra))),
                selected_global=eligible[extra].tolist()))
            print(bank,case,arm,b+100,'same history overlap',len(np.intersect1d(control,extra)),flush=True)
        ids=np.r_[ids,extra];known=np.r_[known,y]
    assert len(ids)==len(set(ids))==1400
    np.testing.assert_array_equal(observed[case][ids],known)
    dest=out/'evaluation/orders'/case
    dest.mkdir(exist_ok=True,parents=True)
    worker.study.save_npz(dest/(arm+'.npz'),local=ids,rows=eligible[ids],known=known)
    test=np.load(view/'test_features.npy',mmap_mode='r')
    near=neighbors(raw,test,ids)
    scores=[]
    for i,b in enumerate(range(100,1401,100)):
        assert np.isin(near[i],ids[:b]).all()
        scores.append(dict(bank=bank,method=arm,condition=case,budget=b,seed=0,annotation_sha256=pin,
            membership_key=membership(eligible[ids[:b]],known[:b]),one_nn=100*np.mean(observed[case][near[i]]==truth),
            test_count=len(truth)))
    (out/'nearest').mkdir(exist_ok=True)
    write_csv(out/'nearest'/f'{case}_{arm}.csv',scores)


def run(bank,condition,arm,scope='screen',external=None):
    assert check() and arm in ARMS
    assert t.sha(MASS/'run_mass.py')=='caa3463b92d3d5421bd6ad262bce0bf3ce74c2aaae23121885c211ec4ae40c9c'
    assert t.sha(MASS/'mass_projection.py')=='56bfe9a039124e588b091a9c16cbd0186577151b9029a8fc300d5f23c80a4012'
    assert condition in (base.CASES[:-1] if bank=='imagenet50' else base.CASES)
    if scope=='screen':
        acquire(bank,condition,arm,external)
    else:
        assert scope=='full'
    ev=load(EVAL/'evaluate.py','native_metrics','9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a')
    ev.ROOT,ev.METHODS=ROOT,ARMS
    ev.fit(bank,arm,condition,scope)


if __name__=='__main__':
    run(*sys.argv[1:])
