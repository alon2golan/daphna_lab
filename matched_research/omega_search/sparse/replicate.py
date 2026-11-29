"""Predeclared 40k subpool confirmations against MaxHerding and the +1 bootstrap control."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from deep_al.vast_noisy.herding_js_followup20261120 import worker

from prepare import ORIGINAL, PROJECTS, ROOT
from selector import Continuation, prepare
from run import SOURCE, load_source

SEEDS = (20261207, 20261208)
CASES = ('cifar100n','clean','sym50','asym50','sym30','asym30','sym20','asym20')
HUMAN = PROJECTS/'cifar100n_expansion_20261129'


class Submatrix:
    """Sorted square submatrix of the immutable native RBF without copying it to disk."""
    def __init__(self, matrix, ids):
        self.matrix = matrix
        self.ids = ids
        self.shape = (len(ids), len(ids))
        self.dtype = matrix.dtype

    def __getitem__(self, key):
        selected = self.ids[key]
        if np.ndim(selected) == 0:
            return self.matrix[selected,self.ids]
        return self.matrix[np.ix_(selected,self.ids)]


def split(seed, n):
    return np.sort(np.random.default_rng(seed).choice(n, 40000, replace=False))


def collect(seed):
    sys.path.insert(0, str(SOURCE/'weights'))
    from weights import target_weights
    risk = load_source('fixed_risk', SOURCE/'unit_risk/risk_only.py')
    original = worker.reference.checked_plan(ORIGINAL)
    human = worker.reference.checked_plan(HUMAN/'herding/js')
    arrays, eligible, _ = worker.reference.load_data(ORIGINAL, original)
    native = worker.reference.similarity(original)
    verified = json.loads((ROOT/'verified.json').read_text())['cache']
    geometry = json.loads((Path(original['geometry'])/'geometry.json').read_text())
    if geometry['files']['rbf']['sha256'] != verified['rbf_sha256']:
        raise ValueError('Native RBF differs from full checksum verified in preparation')
    provenance = json.loads((ORIGINAL/'inputs/provenance.json').read_text())
    for key in ('test.labels','train.labels'):
        if worker.adapters.manifests.file_hash(provenance['files'][key]) != provenance['sha256'][key]:
            raise ValueError('CIFAR100 feature bank label identity changed')
    np.testing.assert_array_equal(np.load(provenance['files']['train.labels']), np.load(HUMAN/'inputs/clean.npy'))
    for name, checksum in human['input_sha256'].items():
        if name == 'eligible.npy' and checksum != original['input_sha256'][name]:
            raise ValueError('Human and synthetic eligible-row maps differ')
    ids = split(seed,len(eligible))
    rows = eligible[ids]
    other = split(SEEDS[1-SEEDS.index(seed)],len(eligible))
    root = ROOT/'replication_40000'/str(seed)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root/'eligible_training_rows.npy', rows)
    matrix = Submatrix(native, ids)
    cache = root/'cache'
    if not (cache/'cache.json').exists():
        first,_ = worker.study.query(matrix, np.empty(0,dtype=np.int64), np.ones(len(ids)))
        prepare(matrix, first, cache)
    first = np.load(cache/'first.npy')
    info = dict(seed=seed, rows=len(rows), original_eligible=len(eligible), overlap_with_other=int(len(np.intersect1d(ids,other))),
                eligible_training_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                original_rbf_sha256=verified['rbf_sha256'],cache=json.loads((cache/'cache.json').read_text()))
    (root/'inputs.json').write_text(json.dumps(info,indent=2))

    # Validate the selective arm using the native dense query on the same history after 400 human labels.
    verification = root/'verified_0500.json'
    if not verification.exists():
        noise = human['noises']['cifar100n']
        oracle = worker.AcquiredOracle(noise['observed_path'], rows, noise['observed_sha256'])
        state = Continuation(cache)
        history, observations = first.copy(), oracle.query(rows[first])
        for budget in (200,300,400,500):
            w = risk.risk_weight('risk_only',matrix,history,observations)
            chosen,gains = state.query(w)
            if budget == 500:
                gold, native_gains = worker.study.query(matrix,history,w)
                np.testing.assert_array_equal(chosen,gold)
                np.testing.assert_allclose(gains/(len(rows)-len(history)),native_gains,rtol=2e-12,atol=1e-15)
                verification.write_text(json.dumps(dict(method='risk_only',condition='cifar100n',
                                                        start=400,end=500,native_order_matched=True)))
            observations = np.r_[observations,oracle.query(rows[chosen])]
            history = np.r_[history,chosen]
    uniform = root/'uniform.npy'
    if not uniform.exists():
        scene = Continuation(cache)
        chunks = [first]
        for _ in range(19):
            chunks.append(scene.query(np.ones(len(ids)))[0])
        np.save(uniform, np.stack(chunks))
    uniform_batches = np.load(uniform)
    train = worker.adapters.unit_features(arrays['train.features'][rows])
    test = worker.adapters.unit_features(arrays['test.features'])
    truth = np.load(provenance['files']['test.labels'])
    labels = {c:(human if c=='cifar100n' else original)['noises'][c] for c in CASES}
    def process(conditions):
        run_cases(root,seed,conditions,labels,rows,matrix,cache,first,uniform_batches,train,test,truth)
    process(('cifar100n','clean'))
    # Use the existing two CPU allocations for the new independent annotation vectors.
    # This reuses the full 45k geometry, not this split's 40k geometry.
    fresh_symmetric(20261215+SEEDS.index(seed),original,arrays,eligible,native,test,truth,provenance)
    process(CASES[2:])


def fresh_symmetric(seed, original, arrays, eligible, native, test, truth, provenance):
    root = ROOT/'fresh_symmetric_45000'/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    clean = np.load(provenance['files']['train.labels'])
    np.testing.assert_array_equal(clean,np.load(HUMAN/'inputs/clean.npy'))
    data = SimpleNamespace(train_labels=clean,classes=100,dataset='cifar100')
    cases = ('sym30','sym40','sym50')
    labels = {}
    for c in cases:
        rate = int(c[3:])/100
        if c in original['noises']:
            reproduced = worker.adapters.generate_noise(data,'sym',rate,0)[0]
            np.testing.assert_array_equal(reproduced,np.load(original['noises'][c]['observed_path']))
        observed,_,info,_ = worker.adapters.generate_noise(data,'sym',rate,seed)
        if int(np.sum(observed!=clean)) != int(len(clean)*rate):
            raise ValueError('Fresh symmetric annotations are not the requested exact flip count')
        file = root/(c+'_observed.npy')
        np.save(file,observed)
        labels[c]=dict(info,observed_path=str(file),observed_sha256=worker.adapters.manifests.file_hash(file))
    native_archive = Path(original['reference_root'])/'trajectories/clean_maxherding'
    uniform_batches = []
    for i in range(1,21):
        with np.load(native_archive/f'query_{i:02d}.npz') as q:
            uniform_batches.append(q['local_indices'])
    cache = ROOT/'cache'
    first = np.load(cache/'first.npy')
    np.testing.assert_array_equal(first,uniform_batches[0])
    shared = {}
    for c in ('clean','cifar100n'):
        stock = HUMAN/'herding/reference' if c=='cifar100n' else Path(original['reference_root'])
        shared[c] = dict(maxherding=str(stock/'trajectories'/f'{c}_maxherding'),
                         bootstrap=str(ROOT/'results'/f'{c}_bootstrap'),
                         risk_only=str(ROOT/'results'/f'{c}_risk_only'))
    info = dict(seed=seed,rows=len(eligible),labels=labels,
                eligible_training_rows_sha256=hashlib.sha256(eligible.tobytes()).hexdigest(),
                original_rbf_sha256=json.loads((cache/'cache.json').read_text())['rbf_sha256'],
                shared_conditions=shared)
    (root/'inputs.json').write_text(json.dumps(info,indent=2))
    train = worker.adapters.unit_features(arrays['train.features'][eligible])
    run_cases(root,seed,cases,labels,eligible,native,cache,first,uniform_batches,train,test,truth)


def run_cases(root,seed,conditions,labels,rows,matrix,cache,first,uniform_batches,train,test,truth):
    sys.path.insert(0,str(SOURCE/'weights'))
    from weights import target_weights
    risk = load_source('fixed_risk_score', SOURCE/'unit_risk/risk_only.py')
    for c in conditions:
        noise = labels[c]
        for arm in ('maxherding','bootstrap','risk_only'):
            folder = root/f'{c}_{arm}'
            folder.mkdir(exist_ok=True)
            done = folder/'metrics.csv'
            if done.exists() and len(done.read_text().splitlines()) == 21:
                continue
            oracle = worker.AcquiredOracle(noise['observed_path'],rows,noise['observed_sha256'])
            state = Continuation(cache)
            history = first.copy()
            observed = oracle.query(rows[first])
            metrics = []
            for i,b in enumerate(range(100,2001,100)):
                if i:
                    if arm=='maxherding':
                        chosen = uniform_batches[i]
                    elif arm=='bootstrap':
                        chosen,_ = state.query(target_weights(matrix,history,observed,'bootstrap'))
                    else:
                        chosen,_ = state.query(risk.risk_weight('risk_only',matrix,history,observed))
                    observed = np.r_[observed,oracle.query(rows[chosen])]
                    history = np.r_[history,chosen]
                pred,_ = worker.evaluate.one_nn(train[history],observed,test,device='cpu')
                metrics.append(dict(seed=seed,condition=c,method=arm,budget=b,one_nn=100*float(np.mean(pred==truth)),
                                    test_count=len(truth),annotation_sha256=noise['observed_sha256'],
                                    membership_key=worker.study.membership_key(rows[history],observed)))
                temporary = done.with_suffix('.tmp')
                with temporary.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=metrics[0],lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(metrics)
                temporary.replace(done)
            np.save(folder/'order.npy',rows[history])
            print(seed,c,arm,metrics[-1]['one_nn'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=SEEDS)
    collect(parser.parse_args().seed)
