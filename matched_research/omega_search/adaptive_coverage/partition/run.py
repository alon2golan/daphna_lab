"""Build two verified 45k all-label herding histories and replay each native classifier."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import probcover_head as heads
import collect_heads
from partition import spherical_kmeans, target_weights
from selector import Continuation

worker = heads.worker
P = heads.PROJECTS
ROOT = P / 'cifar100_partition_weights_20261203'
ACQUIRE = ROOT / 'acquisitions'
CACHE = P / 'cifar100_broadcast_margin_20261129/sparse'
METHODS = ('partition_population','partition_uniform')
CONDITIONS = heads.CONDITIONS
heads.HEADS, heads.ACQUIRE, heads.METHODS = ROOT, ACQUIRE, METHODS
collect_heads.HEADS, collect_heads.ACQUISITIONS = ROOT, ACQUIRE/'runs'


def cluster():
    heads.prepare()
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    x = worker.a.unit_features(arrays['train.features'][eligible])
    clusters, centers, it = spherical_kmeans(x)
    if len(np.unique(clusters)) != 100:
        raise ValueError('Missing cluster')
    dest = ROOT/'clusters.npz'
    if dest.exists():
        with np.load(dest) as prior:
            np.testing.assert_array_equal(clusters, prior['assignments'])
            np.testing.assert_array_equal(eligible, prior['eligible'])
    worker.study.save_npz(dest, assignments=clusters, centers=centers, eligible=eligible, iterations=it)
    print('Spherical clusters',len(np.unique(clusters)),'iterations',it,'cluster sizes',np.bincount(clusters).tolist(),flush=True)


def acquire(method, conditions=CONDITIONS, weight_function=None, observed_condition=None):
    heads.verify_inputs()
    plan = worker.checked_plan(ROOT)
    arrays,eligible,_ = worker.load_data(ROOT,plan)
    with np.load(ROOT/'clusters.npz') as data:
        np.testing.assert_array_equal(data['eligible'], eligible)
        groups = data['assignments']
    first = np.load(CACHE/'cache/first.npy')
    geometry = json.loads((Path(plan['geometry'])/'geometry.json').read_text())
    verified = json.loads((CACHE/'verified.json').read_text())
    if (len(verified['matched'])!=76 or verified['cache']['rbf_sha256'] != geometry['files']['rbf']['sha256']
            or verified['cache'] != json.loads((CACHE/'cache/cache.json').read_text())):
        raise ValueError('Unverified sparse continuation')
    with np.load(P/'cifar100_herding_20261119/study/uniform/after_0000.npz') as q:
        np.testing.assert_array_equal(first,q['local_indices'])
    state=Continuation(CACHE/'cache')
    matrix=worker.similarity(plan)
    history=first.copy()
    nearest_at_budget={}
    train=worker.a.unit_features(arrays['train.features'][eligible])
    test=worker.a.unit_features(arrays['test.features'])
    truth=arrays['test.labels'] if 'test.labels' in arrays else np.load(worker.source.read(ROOT/'inputs/provenance.json')['files']['test.labels'])
    if len(truth)!=10000:
        raise ValueError('Missing clean test observations')
    if observed_condition is not None:
        noise=plan['noises'][observed_condition]
        oracle=worker.AcquiredOracle(noise['observed_path'],eligible,noise['observed_sha256'])
        observed=oracle.query(eligible[history])
    else:
        observed=None
    for budget in plan['budgets']:
        if budget>100:
            if weight_function is None:
                weights=target_weights(groups, history, method)
            else:
                weights=weight_function(groups, history, observed, method)
            chosen,gains=state.query(weights)
            if budget==500:
                native,native_gains=worker.study.query(matrix,history,weights)
                np.testing.assert_array_equal(chosen,native)
                np.testing.assert_allclose(gains/(len(eligible)-len(history)), native_gains, rtol=2e-12, atol=1e-15)
            history=np.r_[history,chosen]
            if observed_condition is not None:
                observed=np.r_[observed,oracle.query(eligible[chosen])]
        _,nearest=worker.evaluate.one_nn(train[history],np.arange(budget),test,device='cpu')
        nearest_at_budget[budget]=nearest
        print(method, budget,flush=True)
    save_histories(method, conditions, plan, eligible, history, nearest_at_budget, truth)


def save_histories(method, conditions, plan, eligible, history, nearest_at_budget, truth):
    """Export every observed-label prefix with its exact test and purchase fingerprint."""
    if len(np.unique(history))!=len(history) or len(history)!=2000:
        raise ValueError('Invalid acquired membership')
    rows=eligible[history]
    for condition in conditions:
        folder=ACQUIRE/'runs'/condition/method
        folder.mkdir(parents=True,exist_ok=True)
        noise=plan['noises'][condition]
        oracle=worker.AcquiredOracle(noise['observed_path'],eligible,noise['observed_sha256'])
        answers=oracle.query(rows)
        records=[]
        for budget in plan['budgets']:
            pred=answers[:budget][nearest_at_budget[budget]]
            records.append(dict(condition=condition,method=method,budget=budget,seed=0,one_nn=100*float(np.mean(pred==truth)),test_count=len(truth),
                                annotation_sha256=noise['observed_sha256'],membership_key=worker.study.membership_key(rows[:budget],answers[:budget])))
        with (folder/'metrics.tmp').open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n'); w.writeheader(); w.writerows(records)
        (folder/'metrics.tmp').replace(folder/'metrics.csv')
        worker.study.save_npz(folder/'history.npz',global_rows=rows,observed_labels=answers,local_indices=history)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['cluster','collect',*METHODS,*map(str,range(20))])
    action=parser.parse_args().action
    if action=='cluster':
        cluster()
    elif action in METHODS:
        acquire(action)
    elif action=='collect':
        collect_heads.collect(ROOT/'accuracy.csv')
    else:
        index=int(action)
        heads.run(CONDITIONS[index//2], METHODS[index%2])
