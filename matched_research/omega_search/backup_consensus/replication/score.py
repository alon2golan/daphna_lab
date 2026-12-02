"""Verify complete reduced-pool trajectories and export all paired observations."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = (20261221, 20261222)
METHODS = ('maxherding', 'bootstrap', 'backup_plurality', 'backup_consensus')
CONDITIONS = ('clean', 'cifar100n', 'sym20', 'sym30', 'sym40', 'sym50', 'asym20', 'asym30', 'asym40', 'asym50')


def paired():
    frames, noises = [], []
    for seed in SEEDS:
        frame = pd.read_csv(ROOT / f'replicate_{seed}.csv')
        expected = pd.MultiIndex.from_product([METHODS, CONDITIONS, range(100, 2001, 100)],
                                              names=['method', 'condition', 'budget'])
        actual = frame.set_index(expected.names).index
        if (not actual.is_unique or not actual.sort_values().equals(expected.sort_values())
                or not frame.pool_seed.eq(seed).all() or frame.pool_sha256.nunique() != 1
                or not frame.one_nn.between(0, 100).all()):
            raise ValueError(f'Incomplete paired experiment {seed}')
        first = frame[frame.budget.eq(100)]
        if first.acquired_order_sha256.nunique() != 1 or first.groupby('condition').one_nn.nunique().ne(1).any():
            raise ValueError('Different initial 100')
        if frame[frame.method.eq('maxherding')].groupby('budget').acquired_order_sha256.nunique().ne(1).any():
            raise ValueError('Unit acquisition depends on label noise')
        metadata = json.loads((ROOT / f'replicate_{seed}.json').read_text())
        if set(metadata) != set(CONDITIONS[2:]):
            raise ValueError('Missing synthetic label manifest')
        noises.append({v['label_sha256'] for v in metadata.values()})
        frames.append(frame)
    if noises[0].intersection(noises[1]) or frames[0].pool_sha256.iat[0] == frames[1].pool_sha256.iat[0]:
        raise ValueError('Replications use repeated pool or synthetic labels')
    scores = pd.concat(frames).pivot(index=['pool_seed', 'pool_sha256', 'condition', 'budget'],
                                     columns='method', values='one_nn').reset_index()
    for method in METHODS[2:]:
        for reference in METHODS[:2]:
            scores[f'{method}_vs_{reference}_pp'] = (scores[method] - scores[reference]).round(2)
    scores['consensus_vs_plurality_pp'] = (scores.backup_consensus - scores.backup_plurality).round(2)
    return scores


if __name__ == '__main__':
    scores = paired()
    scores.to_csv(ROOT / 'paired.csv', index=False, float_format='%.2f')
    window = scores[scores.budget.ge(400)].copy()
    for name in [k for k in window if k.endswith('_pp')]:
        diff = window.groupby('pool_seed')[name]
        print(name, diff.agg(['mean', lambda d: d.gt(0).sum()]).round(4).to_dict())
