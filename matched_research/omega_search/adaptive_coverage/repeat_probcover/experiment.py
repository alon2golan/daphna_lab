"""Native ProbCover audit and paired neural test of discounted additional coverage."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import run as study
from utility import estimate_discount, select, symmetric_error_rate

ROOT=Path(__file__).resolve().parent
ORIGINAL=study.P/'cifar100_probcover_all_20261202'
ELIGIBLE=study.P/'cifar100_published_controls_45k_20261129/inputs/global_rows.npy'
METHODS=('repeat_probcover','fixed_repeat_probcover')
CONDITIONS=study.heads.CONDITIONS
study.ROOT=ROOT
study.ACQUIRE=ROOT/'acquisitions'
study.heads.HEADS=ROOT
study.heads.ACQUIRE=study.ACQUIRE
study.heads.METHODS=METHODS
study.collect_heads.HEADS=ROOT
study.collect_heads.ACQUISITIONS=study.ACQUIRE/'runs'
worker=study.worker


def graph_and_reference():
    eligible=np.load(ROOT/'inputs/eligible.npy')
    np.testing.assert_array_equal(eligible,np.load(ELIGIBLE))
    with np.load(ORIGINAL/'verified.npz') as a:
        expected=a['local_indices'].copy()
        if (str(a['source_sha'])!='7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92'
                or worker.a.manifests.file_hash(ORIGINAL/'edges.npz')!=str(a['edge_sha'])):
            raise ValueError('Unexpected released graph or selector')
    with np.load(ORIGINAL/'edges.npz') as a:
        x,y=a['edges']
    graph=csr_matrix((np.ones(len(x)),(x,y)),shape=(len(eligible),len(eligible)))
    if graph.nnz!=870672 or graph.nnz!=len(x) or not np.all(graph.diagonal()==1):
        raise ValueError('Invalid released ProbCover graph')
    return graph,expected


def verify():
    study.heads.prepare()
    graph,expected=graph_and_reference()
    n=graph.shape[0]
    picked=select(graph,np.zeros(n,dtype=int),np.zeros(n,dtype=bool),0.,2000)
    np.testing.assert_array_equal(picked,expected)
    worker.write(ROOT/'gate.json',dict(matched_order=2000,matched_batches=20,radius=0.65,edges=graph.nnz))
    print('Matched all 2,000 ordered original queries',flush=True)


def acquire(task, corrected=False):
    study.heads.verify_inputs()
    if worker.source.read(ROOT/'gate.json')['matched_order']!=2000:
        raise ValueError('Missing full q=0 equivalence')
    graph,unit=graph_and_reference()
    plan=worker.checked_plan(ROOT)
    arrays,eligible,_=worker.load_data(ROOT,plan)
    train=worker.a.unit_features(arrays['train.features'][eligible])
    test=worker.a.unit_features(arrays['test.features'])
    truth=np.load(worker.source.read(ROOT/'inputs/provenance.json')['files']['test.labels'])
    fixed=task==len(CONDITIONS)
    conditions=CONDITIONS if fixed else (CONDITIONS[task],)
    method='error_repeat_probcover' if corrected else METHODS[int(fixed)]
    if not fixed:
        noise=plan['noises'][conditions[0]]
        oracle=worker.AcquiredOracle(noise['observed_path'],eligible,noise['observed_sha256'])
    hist=np.array([],dtype=int)
    observed=np.array([],dtype=int)
    counts=np.zeros(len(eligible),dtype=int)
    unavailable=np.zeros(len(eligible),dtype=bool)
    nearest={}
    logs=[]
    for b in plan['budgets']:
        pairs=conflicts=0
        if b==100:
            q=0.
        elif fixed:
            q=.5
        else:
            q,pairs,conflicts=estimate_discount(graph,hist,observed)
            if corrected:
                q=symmetric_error_rate(q)
        chosen=select(graph,counts,unavailable,q)
        hist=np.r_[hist,chosen]
        if b==100:
            np.testing.assert_array_equal(hist,unit[:100])
        if not fixed:
            observed=np.r_[observed,oracle.query(eligible[chosen])]
        _,nearest[b]=worker.evaluate.one_nn(train[hist],np.arange(b),test,device='cpu')
        logs.append(dict(budget=b,q=q,pairs=pairs,conflicts=conflicts))
    study.save_histories(method,conditions,plan,eligible,hist,nearest,truth)
    worker.write(ROOT/f'discount_{method}_{conditions[0]}.json',logs)
    print('Verified',method,conditions,len(hist),flush=True)


def early():
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/'inputs/eligible.npy')
    unit=graph_and_reference()[1]
    rows=[]
    for method in METHODS:
        reference=None
        for c in CONDITIONS:
            idx,_,records=study.heads.history(c,method,plan,eligible)
            np.testing.assert_array_equal(idx[:100],eligible[unit[:100]])
            if method=='fixed_repeat_probcover':
                if reference is None:
                    reference=idx
                np.testing.assert_array_equal(idx,reference)
            rows.extend(records)
    if len(rows)!=len(CONDITIONS)*len(METHODS)*20:
        raise ValueError('Incomplete early readout')
    with (ROOT/'one_nn.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['verify','acquire','fit','early','collect'])
    p.add_argument('task',type=int,nargs='?')
    a=p.parse_args()
    if a.mode=='verify':
        verify()
    elif a.mode=='acquire':
        acquire(a.task)
    elif a.mode=='fit':
        study.heads.run(CONDITIONS[a.task//2],METHODS[a.task%2])
    elif a.mode=='early':
        early()
    else:
        study.collect_heads.collect(ROOT/'accuracy.csv')
