"""Reuse the released radius graph, frozen repeat selector and matched held-out native trainer."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import run_confirm as paired
from utility import estimate_discount,select,symmetric_error_rate

ROOT=Path(__file__).resolve().parent
ORIGINAL=paired.P/'cifar100_repeat_probcover_20261203'
PAPER=paired.P/'cifar100_probcover_all_20261202'
PUBLISHED=paired.P/'cifar100_published_controls_45k_20261129'
HUMAN=paired.P/'cifar100n_expansion_20261129/inputs'
CASES=('cifar100n','sym50','clean','asym40')
ARMS=('error_repeat_probcover','fixed_repeat_probcover')
TASKS=[('five',seed,c) for seed in (101,202) for c in CASES]
worker=paired.NATIVE


def configure(method):
    paired.ROOT=ROOT/method
    paired.ORIGINAL=ORIGINAL
    paired.METHOD=method
    paired.TASKS=TASKS


def graph(eligible):
    gate=worker.source.read(ORIGINAL/'gate.json')
    if (gate['matched_order'],gate['edges'],gate['radius'])!=(2000,870672,0.65):
        raise ValueError('Original q=0 equivalence check missing')
    np.testing.assert_array_equal(eligible,np.load(PUBLISHED/'inputs/global_rows.npy'))
    with np.load(PAPER/'verified.npz') as a:
        if str(a['source_sha'])!='7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92' or worker.a.manifests.file_hash(PAPER/'edges.npz')!=str(a['edge_sha']):
            raise ValueError('Original paper graph has changed')
        first=a['local_indices'][:100]
    with np.load(PUBLISHED/'runs/clean/probcover/fits/00100/global_history.npz') as h:
        np.testing.assert_array_equal(eligible[first],h['global_rows'])
    with np.load(PAPER/'edges.npz') as a:
        x,y=a['edges']
    matrix=csr_matrix((np.ones(len(x)),(x,y)),shape=(len(eligible),len(eligible)))
    return matrix,first


def prepare():
    data=worker.source.read(ORIGINAL/'inputs/provenance.json')
    if worker.a.manifests.file_hash(HUMAN/'human.npy')!='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319':
        raise ValueError('Official human vector changed')
    np.testing.assert_array_equal(np.load(data['files']['train.labels']),np.load(HUMAN/'clean.npy'))
    graph(np.load(ORIGINAL/'inputs/eligible.npy'))
    if worker.a.manifests.file_hash(ROOT/'utility.py')!=worker.a.manifests.file_hash(ORIGINAL/'utility.py'):
        raise ValueError('Fixed discount, disagreement mapping or greedy selection code changed')
    for method in ARMS:
        configure(method)
        paired.prepare()


def order_file(seed,condition):
    return paired.ROOT/'five'/str(seed)/'histories'/f'{condition}.npz'


def acquire(i,method):
    _,seed,c=TASKS[i]
    _,root=paired.roots('five',seed)
    plan=worker.checked_plan(root)
    eligible=np.load(root/'inputs/eligible.npy')
    matrix,first=graph(eligible)
    ann=plan['noises'][c]
    oracle=worker.AcquiredOracle(ann['observed_path'],eligible,ann['observed_sha256'])
    counts=np.zeros(len(eligible),dtype=int)
    unavailable=np.zeros(len(eligible),dtype=bool)
    history=np.empty(0,dtype=int)
    labels=np.empty(0,dtype=int)
    discounts=[]
    while len(history)<2000:
        q=0.
        if len(history):
            q=.5 if method==ARMS[1] else symmetric_error_rate(estimate_discount(matrix,history,labels)[0])
        picked=select(matrix,counts,unavailable,q)
        history=np.r_[history,picked]
        labels=np.r_[labels,oracle.query(eligible[picked])]
        discounts.append(q)
    np.testing.assert_array_equal(history[:100],first)
    # The acquisition oracle accepts each row once. Verify the saved purchases independently.
    verification=worker.AcquiredOracle(ann['observed_path'],eligible,ann['observed_sha256'])
    np.testing.assert_array_equal(labels,verification.query(eligible[history]))
    if len(np.unique(history))!=2000:
        raise ValueError('Duplicate repeat coverage purchase')
    if method==ARMS[1] or c in ('clean','cifar100n'):
        archive=ORIGINAL if method==ARMS[1] else ORIGINAL/'symmetric_inversion'
        with np.load(archive/'acquisitions/runs'/c/method/'history.npz') as h:
            np.testing.assert_array_equal(history,h['local_indices'])
            np.testing.assert_array_equal(eligible[history],h['global_rows'])
            if c in ('clean','cifar100n'):
                np.testing.assert_array_equal(labels,h['observed_labels'])
    path=order_file(seed,c)
    path.parent.mkdir(parents=True,exist_ok=True)
    worker.study.save_npz(path,rows=eligible[history],local=history,labels=labels,q=np.array(discounts),annotation_sha256=ann['observed_sha256'])


def fit(i):
    _,seed,c=TASKS[i]
    def validated(eligible):
        _,root=paired.roots('five',seed)
        ann=worker.checked_plan(root)['noises'][c]
        with np.load(order_file(seed,c)) as h:
            rows=h['rows']
            if str(h['annotation_sha256'])!=ann['observed_sha256'] or len(np.unique(rows))!=2000:
                raise ValueError('Wrong held-out draw or repeat purchase order')
            np.testing.assert_array_equal(rows,eligible[h['local']])
            np.testing.assert_array_equal(h['labels'],worker.AcquiredOracle(ann['observed_path'],eligible,ann['observed_sha256']).query(rows))
        return rows
    paired.purchased_rows=validated
    paired.fit(i)


def collect():
    rows=[]
    for arm in ARMS:
        for _,seed,c in TASKS:
            path=ROOT/arm/'five'/str(seed)/f'{c}.csv'
            if path.exists():
                with path.open() as s:
                    rows.extend(csv.DictReader(s))
    if rows:
        dest=ROOT/'candidate_native.csv'
        with dest.with_suffix('.tmp').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        dest.with_suffix('.tmp').replace(dest)
    print(len(rows),'new matched native classifiers',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','acquire','fit','collect'])
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.action=='prepare':
        prepare()
    elif a.action=='collect':
        collect()
    else:
        arm=ARMS[a.index//len(TASKS)]
        configure(arm)
        i=a.index%len(TASKS)
        if a.action=='acquire':
            acquire(i,arm)
        else:
            fit(i)
