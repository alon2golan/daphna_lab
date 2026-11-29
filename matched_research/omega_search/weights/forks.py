"""Buy 100 new labels with weighted coverage from a shared full-pool MaxHerding prefix."""
import argparse
import json

import numpy as np

from run import ARMS, CONDITIONS, HUMAN, REFERENCE, ROOT, worker
from weights import target_weights


def run(condition):
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    matrix = worker.similarity(plan)
    noise = plan['noises'][condition]
    source = REFERENCE / 'trajectories/clean_maxherding/selected_indices.npy'
    history = np.load(source)
    lookup = np.full(len(arrays['train.features']), -1, dtype=int)
    lookup[eligible] = np.arange(len(eligible))
    history_local = lookup[history]
    if (history_local < 0).any():
        raise ValueError('Reference trajectory outside the eligible pool')
    normalize = worker.a.unit_features
    test = normalize(arrays['test.features'])
    truth = np.load(worker.source.read(ROOT / 'inputs/provenance.json')['files']['test.labels'])
    archive = HUMAN / 'herding/reference' if condition == 'cifar100n' else REFERENCE
    dest = ROOT / 'forks' / condition
    dest.mkdir(parents=True, exist_ok=True)
    for budget in (400, 800, 1200, 1600):
        prefix = history_local[:budget]
        for method in ('maxherding',) + ARMS:
            path = dest / f'{method}_{budget}.json'
            if path.is_file():
                continue
            oracle = worker.AcquiredOracle(noise['observed_path'], eligible, noise['observed_sha256'])
            observed = oracle.query(eligible[prefix])
            if method == 'maxherding':
                chosen = history_local[budget:budget + 100]
            else:
                omega = target_weights(matrix, prefix, observed, method)
                chosen, _ = worker.study.query(matrix, prefix, omega)
            if len(np.unique(np.r_[prefix, chosen])) != budget + 100:
                raise ValueError('Duplicate purchase')
            rows = eligible[np.r_[prefix, chosen]]
            answers = np.r_[observed, oracle.query(eligible[chosen])]
            pred, _ = worker.evaluate.one_nn(normalize(arrays['train.features'][rows]), answers, test, device='cpu')
            accuracy = (pred == truth).mean() * 100
            if method == 'maxherding':
                expected = archive / 'trajectories' / f'{condition}_maxherding' / f'budget_{budget+100:04d}/metrics.json'
                if expected.exists():
                    np.testing.assert_allclose(accuracy, worker.source.read(expected)['accuracy_1nn_percent'], atol=.011, rtol=0)
            record = dict(condition=condition, method=method, prefix=budget, budget=budget + 100,
                          test_count=len(truth), one_nn_percent=accuracy, new_rows=eligible[chosen].tolist())
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(record) + '\n')
            temp.replace(path)
            print(condition, method, budget, accuracy, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index', type=int)
    args = p.parse_args()
    run(CONDITIONS[args.index])
