"""Acquire the consensus arm on a previously frozen 40k pool and pair its three references."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from replicate import HUMAN, ORIGINAL, ROOT, SEEDS, Submatrix, split, worker
from selector import Continuation
from weights import target_weights

WORK = Path(__file__).resolve().parent
METHOD = 'backup_consensus'
REFERENCES = ('bootstrap', 'maxherding', 'risk_only')
BUDGETS = list(range(100, 2001, 100))
HUMAN_HASH = 'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def run(task):
    seed, condition = SEEDS[task // 2], ('clean', 'cifar100n')[task % 2]
    archived = ROOT / 'replication_40000' / str(seed)
    info = json.loads((archived / 'inputs.json').read_text())
    original = worker.reference.checked_plan(ORIGINAL)
    human = worker.reference.checked_plan(HUMAN / 'herding/js')
    provenance = json.loads((ORIGINAL / 'inputs/provenance.json').read_text())
    for key in ('train.labels', 'test.labels', 'train.features', 'test.features'):
        if worker.adapters.manifests.file_hash(provenance['files'][key]) != provenance['sha256'][key]:
            raise ValueError(f'Feature bank changed: {key}')
    np.testing.assert_array_equal(np.load(provenance['files']['train.labels']), np.load(HUMAN / 'inputs/clean.npy'))
    if worker.adapters.manifests.file_hash(HUMAN / 'inputs/human.npy') != HUMAN_HASH:
        raise ValueError('Unexpected human annotations')
    arrays, eligible, _ = worker.reference.load_data(ORIGINAL, original)
    ids = split(seed, len(eligible))
    rows = eligible[ids]
    np.testing.assert_array_equal(rows, np.load(archived / 'eligible_training_rows.npy'))
    row_hash = hashlib.sha256(rows.tobytes()).hexdigest()
    if (len(rows), row_hash, len(np.intersect1d(ids, split(SEEDS[1-task//2], len(eligible))))) != (40000, info['eligible_training_rows_sha256'], 35576):
        raise ValueError('Unexpected eligible pool')
    cache = archived / 'cache'
    geometry = json.loads((Path(original['geometry']) / 'geometry.json').read_text())
    if (info['original_rbf_sha256'] != geometry['files']['rbf']['sha256']
            or info['cache'] != json.loads((cache / 'cache.json').read_text())
            or not json.loads((archived / 'verified_0500.json').read_text())['native_order_matched']):
        raise ValueError('Missing exact cached geometry verification')
    matrix = Submatrix(worker.reference.similarity(original), ids)
    state = Continuation(cache)
    first = np.load(cache / 'first.npy')
    history = first.copy()
    noise = (human if condition == 'cifar100n' else original)['noises'][condition]
    if condition == 'cifar100n' and noise['observed_sha256'] != HUMAN_HASH:
        raise ValueError('Human input does not use the official vector')
    oracle = worker.AcquiredOracle(noise['observed_path'], rows, noise['observed_sha256'])
    observed = oracle.query(rows[history])
    refs = {}
    for arm in REFERENCES:
        directory = archived / f'{condition}_{arm}'
        order = np.load(directory / 'order.npy')
        np.testing.assert_array_equal(order[:100], rows[first])
        if len(order) != 2000 or len(np.unique(order)) != 2000 or not np.isin(order, rows).all():
            raise ValueError('Invalid reference history')
        with (directory / 'metrics.csv').open() as stream:
            metrics = list(csv.DictReader(stream))
        if [int(m['budget']) for m in metrics] != BUDGETS:
            raise ValueError('Incomplete reference')
        audit_oracle = worker.AcquiredOracle(noise['observed_path'], rows, noise['observed_sha256'])
        reference_labels = audit_oracle.query(order)
        for item, b in zip(metrics, BUDGETS):
            key = worker.study.membership_key(order[:b], reference_labels[:b])
            if (item['membership_key'], int(item['test_count']), int(item['seed']), item['method'], item['condition'], item['annotation_sha256']) != (key, 10000, seed, arm, condition, noise['observed_sha256']):
                raise ValueError(f'Unmatched reference {arm}/{b}')
        refs[arm] = metrics
    test = worker.adapters.unit_features(arrays['test.features'])
    train = worker.adapters.unit_features(arrays['train.features'][rows])
    truth = np.load(provenance['files']['test.labels'])
    output = []
    for index, b in enumerate(BUDGETS):
        if index:
            weights = target_weights(matrix, history, observed, METHOD)
            chosen, gains = state.query(weights)
            if b == 500:
                dense, dense_gains = worker.study.query(matrix, history, weights)
                np.testing.assert_array_equal(dense, chosen)
                np.testing.assert_allclose(gains / (len(rows)-len(history)), dense_gains, rtol=2e-12, atol=1e-15)
            history = np.r_[history, chosen]
            observed = np.r_[observed, oracle.query(rows[chosen])]
        pred, _ = worker.evaluate.one_nn(train[history], observed, test, device='cpu')
        score = 100*float(np.mean(pred == truth))
        row = dict(seed=seed, condition=condition, budget=b)
        row.update({arm:float(metrics[index]['one_nn']) for arm, metrics in refs.items()})
        row[METHOD] = score
        row.update({f'vs_{arm}_pp':round(score-row[arm], 2) for arm in REFERENCES})
        if b == 100 and any(abs(row[arm]-score) > .021 for arm in REFERENCES):
            raise ValueError('Warm start accuracy mismatch')
        row.update(annotation_sha256=noise['observed_sha256'], eligible_training_rows_sha256=row_hash,
                   membership_key=worker.study.membership_key(rows[history], observed))
        output.append(row)
        print(seed, condition, b, score, flush=True)
    np.save(WORK/f'order_{task}.npy', rows[history])
    with (WORK/f'paired_{task}.pending').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    (WORK/f'paired_{task}.pending').replace(WORK/f'paired_{task}.csv')


if __name__ == '__main__':
    run(int(sys.argv[1]))
