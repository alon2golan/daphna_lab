"""Apply the assignment weights to unchanged native Gaussian/ProbCover acquisitions."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from assignment import ARMS, BUDGETS, CASES, PARENTS, profiles, validate
from split_selector import Continuation
from native import worker
from exploratory_nn import neighbors

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
GEOM=P/'directional_label_weight_20261212'
OLD=P/'graph_variance_weight_20261211'
sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
from maxhead import membership,read_order,t,write_csv
t.CASES=CASES


def write(path,value):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def geometry(bank,src,family):
    folder=GEOM/bank;meta=t.read(folder/'geometry.json')
    with np.load(folder/'starts.npz') as z:first=z[family]
    assert t.sha(folder/'starts.npz')==meta['saved']['starts.npz']
    if family=='max':
        cache=P/'cifar100_broadcast_margin_20261129/sparse/cache' if bank=='byol' else src/'geometry/cache'
        state=Continuation(cache)
        np.testing.assert_array_equal(first,np.load(cache/'first.npy'))
        assert t.read(cache/'cache.json')['rbf_sha256']==meta['kernel_sha256']
        def query(ids,w,trial=False):
            s=state
            if trial:
                s=copy.copy(state);s.acquired=state.acquired.copy();s.coverage=state.coverage.copy()
            return s.query(w)[0]
    else:
        sys.path.insert(0,str(P/'provisional_agreement_20261212'))
        from acquire import load_source
        pc=load_source('cifar100_probcover_all_20261202/run.py','assignment_original_pc',
                       '1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17')
        orig,weighted=pc.selectors()
        pairs=np.load(folder/'ball_edges.npy',mmap_mode='r')
        assert t.sha(folder/'ball_edges.npy')==meta['saved']['ball_edges.npy']
        def query(ids,w,trial=False):
            return np.asarray(pc.query(orig,weighted,pairs,ids,w),dtype=int)
        ones=np.ones(meta['n']);ix=np.array([],int)
        np.testing.assert_array_equal(pc.query(orig,None,pairs,ix,ones),first)
    return first,query,meta


def prepare(bank):
    out=ROOT/bank
    _,src,view,eligible,annot,obs,truth=t.archive(bank)
    partition=t.read(out/'partition.json')
    assert partition['file_sha256']==t.sha(out/'partition.npz')
    with np.load(out/'partition.npz') as z:np.testing.assert_array_equal(z['eligible'],eligible)
    assert partition['input_sha256']==t.sha(view/'train_features.npy')
    manifest=OLD/bank/'evaluation_manifest.json'
    shared=out/'evaluation_manifest.json'
    try:shared.symlink_to(manifest)
    except FileExistsError:assert shared.resolve()==manifest.resolve()
    audit=dict(formula_checks=validate(),cluster_ids=partition['cluster_ids_sha256'])
    for family,parent in PARENTS.items():
        first,query,meta=geometry(bank,src,family)
        assert meta['eligible_sha256']==t.sha(src/'inputs/eligible.npy')
        order=read_order(bank,src,'clean',parent,eligible)
        np.testing.assert_array_equal(order[:100],first)
        history=first.copy()
        for b in BUDGETS[:-1]:
            new=query(history,np.ones(len(eligible)))
            np.testing.assert_array_equal(new,order[b:b+100]);history=np.r_[history,new]
        audit[parent]={'ordered_unit_replay':len(history),'first_batch_common':len(first)}
    write(out/'replay.json',audit)
    print(bank,audit,flush=True)


def acquire(bank,case,arm):
    out=ROOT/bank
    tracefile=out/'traces'/f'{case}_{arm}.json'
    if tracefile.is_file() and (out/'nearest'/f'{case}_{arm}.csv').is_file():return
    _,src,view,eligible,annot,obs,truth=t.archive(bank)
    family=arm.rsplit('_',1)[1];parent=PARENTS[family];c=50 if bank=='imagenet50' else 100
    assert t.read(out/'replay.json')[parent]['ordered_unit_replay']==1400
    proof=t.read(out/'partition.json')
    assert t.sha(out/'partition.npz')==proof['file_sha256']
    with np.load(out/'partition.npz') as p:
        groups=p['groups'];np.testing.assert_array_equal(eligible,p['eligible'])
    raw=read_order(bank,src,'clean',parent,eligible)
    ids,query,meta=geometry(bank,src,family)
    assert meta['classes']==c and proof['eligible_sha256']==meta['eligible_sha256']
    path,pin=annot[case];oracle=worker.AcquiredOracle(path,eligible,pin);known=oracle.query(eligible[ids])
    traces=[]
    for b in BUDGETS[:-1]:
        w,other,line=profiles(groups,ids,known,c,arm)
        alt=query(ids,other,trial=True) if b in (100,700,1300) else None
        extra=query(ids,w)
        assert len(extra)==len(np.unique(extra))==100 and not np.isin(extra,ids).any()
        if alt is not None:line['same_history_ablation_batch_overlap']=len(np.intersect1d(alt,extra))
        ids=np.r_[ids,extra];known=np.r_[known,oracle.query(eligible[extra])]
        line['overlap_with_direct_parent']=len(np.intersect1d(ids,raw[:len(ids)]))
        traces.append(line)
    np.testing.assert_array_equal(known,obs[case][ids])
    dest=out/'evaluation/orders'/case;dest.mkdir(parents=True,exist_ok=True)
    worker.study.save_npz(dest/f'{arm}.npz',local=ids,rows=eligible[ids],known=known)
    nn=neighbors(np.load(view/'train_features.npy',mmap_mode='r'),np.load(view/'test_features.npy',mmap_mode='r'),ids)
    data=[]
    for j,b in enumerate(BUDGETS):
        assert np.isin(nn[j],ids[:b]).all()
        data.append(dict(bank=bank,method=arm,condition=case,seed=0,budget=b,annotation_sha256=pin,
            membership_key=membership(eligible[ids[:b]],known[:b]),one_nn=100*np.mean(obs[case][nn[j]]==truth),test_count=len(truth)))
    nearest=out/'nearest';nearest.mkdir(exist_ok=True);write_csv(nearest/f'{case}_{arm}.csv',data)
    tracefile.parent.mkdir(exist_ok=True);write(tracefile,traces)
    print(bank,case,arm,len(ids),flush=True)


def fit(bank,arm,case):
    spec=importlib.util.spec_from_file_location('stock_grid_evaluation',OLD/'evaluate.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    ev.ROOT=ROOT;ev.METHODS=ARMS
    ev.fit(bank,arm,case,'full' if case=='clean' else 'screen')


if __name__=='__main__':
    stage,bank=sys.argv[1:3]
    if stage=='prepare':prepare(bank)
    else:
        cases=CASES[:-1] if bank=='imagenet50' else CASES
        case,arm=[(c,a) for c in cases for a in ARMS][int(sys.argv[3])]
        if stage=='acquire':acquire(bank,case,arm)
        elif stage=='fit':fit(bank,arm,case)
        else:raise ValueError(stage)
