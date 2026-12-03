"""Run the unmodified published PC selector from empty on the two verified 40k graphs."""
import argparse
import csv
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

import native_pool as core

sys.path[1:1]=[str(core.P/'cifar100_support_pool_confirm_20261203'),str(core.P/'cifar100_broadcast_margin_20261129/sparse')]
import confirm_pool as pool

ROOT=core.ROOT
PAPER=core.P/'cifar100_probcover_all_20261202'
CASES=('cifar100n','clean','sym50','asym40')
core.CASES=CASES
core.METHODS=('probcover',)
core.TASKS=[(seed,c,'probcover') for seed,_ in core.POOLS for c in CASES]
ALL=range(100,2001,100)


def existing_orders(seed):
    skip={'inputs','trajectories','runs','source','model_cache','nn_cache','outputs','locks','runtime_deps','data','logs','cache','artifacts','models','geometry','acquisitions'}
    parents=[(p,0) for p in core.P.iterdir() if p.is_dir() and p!=ROOT and p.name.startswith(('cifar','vast'))]
    roots=[]
    while parents:
        p,depth=parents.pop()
        with os.scandir(p) as children:
            for child in children:
                if not child.is_dir(follow_symlinks=False) or child.name in skip or child.name.startswith(('.','budget_','calibration_')):
                    continue
                if child.name==str(seed):
                    roots.append(Path(child.path))
                elif depth<3:
                    parents.append((Path(child.path),depth+1))
    candidates=[]
    for root in roots:
        for pattern in ('probcover','*/probcover','runs/*/probcover','trajectories/*_probcover'):
            for folder in root.glob(pattern):
                for name in ('order.npz','history.npz','order.npy','selected_indices.npy','fits/02000/global_history.npz'):
                    if (folder/name).is_file():
                        candidates.append(folder/name)
    return sorted(set(roots)),sorted(set(candidates))


def load_paper():
    path=PAPER/'run.py'
    spec=importlib.util.spec_from_file_location('paper_native_probcover',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_rows(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def acquire(rep):
    seed,_=core.POOLS[rep]
    root=ROOT/str(seed)
    _,eligible,arrays,plan,graph,_,truth=pool.inputs(rep)
    np.testing.assert_array_equal(eligible,np.load(root/'inputs/eligible.npy'))
    paper=load_paper()
    released,_=paper.selectors()
    edges=np.asarray(graph.nonzero(),dtype=np.int32)
    if edges.shape!=(2,graph.nnz) or np.any(graph.diagonal()!=1) or not np.all(graph.data==1):
        raise ValueError('Invalid induced radius graph')
    historical,files=existing_orders(seed)
    pool_sha=hashlib.sha256(eligible.tobytes()).hexdigest()
    edge_sha=hashlib.sha256(edges.tobytes()).hexdigest()
    unit=np.ones(len(eligible))
    chosen=np.empty(0,dtype=int)
    for folder in [root,*historical]:
        provenance=folder/'paper_order.json'
        saved=folder/'order.npz'
        if not provenance.is_file() or not saved.is_file():
            continue
        entry=core.worker.source.read(provenance)
        if (entry.get('selector_sha256'),entry.get('pool_rows_sha256'),entry.get('edge_sha256'),entry.get('empty_start'))!=(paper.PC_SHA,pool_sha,edge_sha,True):
            continue
        with np.load(saved) as a:
            np.testing.assert_array_equal(eligible[a['local']],a['rows'])
            if hashlib.sha256(a['rows'].tobytes()).hexdigest()!=entry['ordered_global_rows_sha256']:
                raise ValueError('Invalid verified paper acquisition artifact')
            chosen=a['local']
        files.append(saved)
        break
    if not len(chosen):
        for _ in ALL:
            chosen=np.r_[chosen,paper.query(released,None,edges,chosen,unit)]
    rows=eligible[chosen]
    matches=[]
    for path in files:
        if path.suffix=='.npz':
            with np.load(path) as a:
                arrays_to_check=[a[k] for k in ('global_rows','local_indices','rows','local') if k in a]
        else:
            arrays_to_check=[np.load(path)]
        if any(np.array_equal(x,rows) or np.array_equal(x,chosen) for x in arrays_to_check):
            matches.append(path)
    if len(np.unique(rows))!=2000 or len(rows)!=2000:
        raise ValueError('Invalid paper acquisition order')
    core.worker.study.save_npz(root/'order.npz',local=chosen,rows=rows)
    core.worker.write(root/'paper_order.json',dict(selector_sha256=paper.PC_SHA,graph_edges=graph.nnz,
        pool_rows_sha256=pool_sha,edge_sha256=edge_sha,
        ordered_global_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),empty_start=True,
        original_max_start_overlap=len(np.intersect1d(rows[:100],eligible[np.load(core.SPARSE/str(seed)/'cache/first.npy')])),
        historical_seed_roots=[str(p.relative_to(core.P)) for p in historical],paper_order_files=[str(p.relative_to(core.P)) for p in files],
        verified_matching_orders=[str(p.relative_to(core.P)) for p in matches]))
    train=core.worker.a.unit_features(arrays['train.features'][rows])
    test=core.worker.a.unit_features(arrays['test.features'])
    nearest={b:core.worker.evaluate.one_nn(train[:b],np.arange(b),test,device='cpu')[1] for b in ALL}
    out=[]
    for c in CASES:
        ann=plan['noises'][c]
        labels=core.worker.AcquiredOracle(ann['observed_path'],eligible,ann['observed_sha256']).query(rows)
        for b,nn in nearest.items():
            out.append(dict(pool_seed=seed,condition=c,method='probcover',budget=b,noise_draw=ann['draw'],
                annotation_sha256=ann['observed_sha256'],membership_key=core.worker.study.membership_key(rows[:b],labels[:b]),
                one_nn=float(100*np.mean(labels[nn]==truth))))
    write_rows(root/'one_nn.csv',out)


def history(seed,c,method,plan):
    root=ROOT/str(seed)
    eligible=np.load(root/'inputs/eligible.npy')
    with np.load(root/'order.npz') as a:
        rows=a['rows']
        np.testing.assert_array_equal(eligible[a['local']],rows)
    origin=core.worker.source.read(root/'paper_order.json')
    if not origin['empty_start'] or origin['ordered_global_rows_sha256']!=hashlib.sha256(rows.tobytes()).hexdigest():
        raise ValueError('Paper order changed')
    with (root/'one_nn.csv').open() as f:
        saved={int(r['budget']):r for r in csv.DictReader(f) if r['condition']==c and r['method']==method and int(r['pool_seed'])==seed}
    if set(saved)!=set(ALL):
        raise ValueError('Incomplete paper purchases')
    ann=plan['noises'][c]
    labels=core.worker.AcquiredOracle(ann['observed_path'],eligible,ann['observed_sha256']).query(rows)
    for b,r in saved.items():
        if r['membership_key']!=core.worker.study.membership_key(rows[:b],labels[:b]) or r['annotation_sha256']!=ann['observed_sha256']:
            raise ValueError('Paper checkpoint differs from saved order or observed labels')
    return eligible,rows,labels,saved


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','acquire','audit','fit','collect'])
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    core.history=history
    if a.action=='prepare':
        core.prepare()
    elif a.action=='acquire':
        acquire(a.index)
    elif a.action=='audit':
        core.audit('main')
        out=[]
        for seed,_ in core.POOLS:
            with (ROOT/str(seed)/'one_nn.csv').open() as f:
                out.extend(csv.DictReader(f))
        write_rows(ROOT/'one_nn.csv',out)
    elif a.action=='fit':
        core.fit(a.index)
    else:
        core.collect()
