"""Full-pool U-Herding with projected acquisition margins, on the sealed source banks."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch
from split_selector import Continuation
from native import worker
from snapshot_io import use_copied_inputs
import grid
from exploratory_nn import neighbors

from mass_projection import ARMS,CASES,check,digest,native_posterior,project

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
OLD=P/'graph_variance_weight_20261211'
sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
from maxhead import membership,t,write_csv


def previous(bank,src,case,eligible):
    if bank!='byol':
        folder=src/'orders'/case
        with np.load(folder/'uherding.npz') as d:
            ids=d['local'][:1400]
            np.testing.assert_array_equal(eligible[ids],d['rows'][:1400])
        return ids,lambda b:folder/f'cal_{b:04d}'
    study=P/'cifar100_herding_20261119/study'
    if case in ('sym40','asym40'):study=P/'cifar100_grid_fill_20261201'
    if case=='cifar100n':study=P/'cifar100n_expansion_20261129/herding/reference'
    folder=study/'trajectories'/(case+'_uherding')
    rows=np.load(folder/'inputs_1400/partitions/labeled_indices.npy')
    inv=np.full(50000,-1,int);inv[eligible]=np.arange(len(eligible))
    ids=inv[rows]
    assert len(ids)==len(np.unique(ids))==1400 and np.all(ids>=0)
    return ids,lambda b:folder/f'calibration_{b:04d}'


def save(path,record):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)


def raw_state(state):
    other=copy.copy(state)
    other.acquired=state.acquired.copy();other.coverage=state.coverage.copy()
    return other


def run(bank,case):
    check();t.CASES=CASES
    _,src,view,eligible,annotation,observed,truth=t.archive(bank)
    cache=P/'cifar100_broadcast_margin_20261129/sparse/cache' if bank=='byol' else src/'geometry/cache'
    use_copied_inputs(worker.evaluate.inputs)
    cfg=grid.config() if bank=='imagenet50' else worker.load_data(src,worker.checked_plan(src))[2]
    assert (cfg.RNG_SEED,cfg.OPTIM.MAX_EPOCH,cfg.MODEL.NUM_CLASSES)==(0,300,50 if bank=='imagenet50' else 100)
    raw=np.load(view/'train_features.npy',mmap_mode='r')
    test=np.load(view/'test_features.npy',mmap_mode='r')
    unit=worker.a.unit_features(raw)
    posterior=native_posterior(worker.evaluate)
    archive,arch_probe=previous(bank,src,case,eligible)
    full,pin=annotation[case]
    offsets=np.load(cache/'first.npy')
    np.testing.assert_array_equal(offsets,archive[:100])
    folder=ROOT/bank
    folder.mkdir(exist_ok=True)
    manifest=OLD/bank/'evaluation_manifest.json'
    link=folder/'evaluation_manifest.json'
    try:link.symlink_to(manifest)
    except FileExistsError:assert link.resolve()==manifest.resolve()
    meta=t.read(link)
    assert meta['feature_sha256']==t.sha(view/'train_features.npy') and meta['annotations'][case][1]==pin
    shared=folder/'evaluation/orders'/case;shared.mkdir(exist_ok=True,parents=True)
    parent_output=None
    for arm in ('uherding_replay',*ARMS):
        oracle=worker.AcquiredOracle(full,eligible,pin)
        state=Continuation(cache);ids=offsets.copy();known=oracle.query(eligible[ids])
        work=folder/'rounds'/case/arm;work.mkdir(exist_ok=True,parents=True)
        for b in range(100,1400,100):
            path=work/f'{b:04d}.npz';record=work/f'{b:04d}.json'
            if path.exists() and record.exists():
                with np.load(path) as d:
                    np.testing.assert_array_equal(d['input'],ids)
                    extra=d['selected'];extra_y=oracle.query(eligible[extra])
                    np.testing.assert_array_equal(d['observed'],extra_y)
                for j in extra:state.add(j)
            else:
                same=np.array_equal(ids,archive[:b])
                archived=arch_probe(b)
                cached=same and (archived/'best.pt').exists() and (archived/'training_summary.json').exists()
                with tempfile.TemporaryDirectory() as scratch:
                    source=Path(scratch)/'head'
                    if cached:
                        source.mkdir()
                        for name in ['best.pt','training_summary.json']:shutil.copyfile(archived/name,source/name)
                    p,old,info=posterior(raw,unit,ids,known,cfg,source)
                    weightsource=t.sha(source/'best.pt')
                method='uherding' if arm=='uherding_replay' else arm
                q,diag=project(p,method)
                w=worker.study.margin_weights(q)
                if method=='uherding':
                    np.testing.assert_array_equal(w,old)
                    extra,_=state.query(w)
                    raw_choice=extra.copy()
                else:
                    raw_choice,_=raw_state(state).query(old)
                    extra,_=state.query(w)
                    if b==100:np.testing.assert_array_equal(raw_choice,parent_output[100:200])
                extra_y=oracle.query(eligible[extra])
                assert len(extra)==len(np.unique(extra))==100 and not np.isin(extra,ids).any()
                worker.study.save_npz(path,input=ids,selected=extra,observed=extra_y,raw_same_history=raw_choice)
                diag.update(bank=bank,case=case,arm=arm,b=int(b),annotation_sha256=pin,uses_archived_classifier=bool(cached),
                       source_classifier_sha256=weightsource,temperature=float(info['temperature']),
                       class_mass_before=p.mean(0).tolist(),class_mass_after=q.mean(0).tolist(),
                       input_is_archived=bool(same),next_ordered_matches_archive=int(np.sum(extra==archive[b:b+100])),
                       same_history_shared=int(len(np.intersect1d(raw_choice,extra))),raw_margin_sha256=digest(old),
                       effective_margin_sha256=digest(w),mean_abs_weight_change=float(np.mean(np.abs(old-w))),
                       cumulative_shared_with_archive=int(len(np.intersect1d(np.r_[ids,extra],archive[:b+100]))))
                save(record,diag)
            ids=np.r_[ids,extra];known=np.r_[known,extra_y]
        np.testing.assert_array_equal(known,observed[case][ids])
        if arm=='uherding_replay':parent_output=ids.copy()
        worker.study.save_npz(shared/(arm+'.npz'),local=ids,rows=eligible[ids],known=known)
        nearest=neighbors(raw,test,ids)
        results=[]
        for i,b in enumerate(range(100,1401,100)):
            assert np.isin(nearest[i],ids[:b]).all()
            results.append(dict(bank=bank,method=arm,condition=case,budget=b,seed=0,annotation_sha256=pin,
                         membership_key=membership(eligible[ids[:b]],known[:b]),one_nn=100*np.mean(observed[case][nearest[i]]==truth),
                         test_count=len(truth),shared_raw_archive=len(np.intersect1d(ids[:b],archive[:b])),
                         shared_replayed_parent=len(np.intersect1d(ids[:b],parent_output[:b]))))
        dest=folder/'nearest';dest.mkdir(exist_ok=True)
        write_csv(dest/(case+'_'+arm+'.csv'),results)
        print(bank,case,arm,'acquired',len(ids),int(np.sum(ids==archive)),flush=True)


def score(bank,case):
    spec=importlib.util.spec_from_file_location('original_native_grid',OLD/'evaluate.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    ev.ROOT=ROOT;ev.METHODS=('uherding_replay',*ARMS)
    for m in ev.METHODS:
        ev.fit(bank,m,case,'full')


if __name__=='__main__':
    action,bank,number=sys.argv[1:]
    case=(CASES[:-1] if bank=='imagenet50' else CASES)[int(number)]
    if action=='acquire':run(bank,case)
    elif action=='fit':score(bank,case)
    else:raise ValueError(action)
