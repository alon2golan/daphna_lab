"""Separate the representation used to compare directions from the coverage kernel."""
import sys
import numpy as np
import pandas as pd
from evidence import HERE, BANKS, cases, lock, select
from vote_space import score_all

RULES = ['onlyf', 'jointf', 'meanf']
PHASE = 'overlap'


def overlap(a, b, rule):
    if rule == 'jointf':
        return np.maximum(a, 0)*np.maximum(b, 0)
    if rule == 'onlyf':
        return np.square(b)
    if rule == 'meanf':
        return (np.square(a)+np.square(b))/2
    raise ValueError(rule)


class Shared:
    def __init__(self, xc, ask):
        self.x = xc
        self.n = 0
        self.m = np.zeros(len(xc))

    def __call__(self, z, ids, rule):
        new = ids[self.n:]
        a = z[new] @ z.T
        b = (self.x[new] @ self.x.T).astype(float)
        self.m += overlap(a, b, rule).sum(axis=0)
        self.n = len(ids)
        return 1/(1+self.m)


def generate(b):
    # One actual acquisition per variant. Reuse the identical indices for every paired vector.
    select(b, PHASE, RULES, factory=Shared, invariant=True)
    with np.load(HERE/f'evidence_{PHASE}_{b}.npz') as paths:
        for m in RULES:
            for c in cases(b):
                np.testing.assert_array_equal(paths['clean_'+m], paths[c+'_'+m])
    labels = pd.read_csv(HERE/'cv_extra_lock.csv')
    labels = labels[labels.bank.eq(b)&labels.method.eq('scalar')]
    assert len(labels) == 8
    pins = pd.read_csv(HERE/f'evidence_{PHASE}_manifest_{b}.csv').query('condition=="clean"')
    copies = []
    paths = np.load(HERE/f'evidence_{PHASE}_{b}.npz')
    extra = {}
    for r in labels.itertuples():
        copies.append(pins.assign(condition=r.condition, annotation_sha256=r.annotation_sha256))
        for m in RULES:
            extra[r.condition+'_'+m] = paths['clean_'+m]
    pd.concat(copies, ignore_index=True).to_csv(HERE/f'evidence_syn_overlap_manifest_{b}.csv', index=False)
    np.savez_compressed(HERE/f'evidence_syn_overlap_{b}.npz', **extra)


def rank():
    from noise_report import KEY
    data = pd.concat([pd.read_csv(HERE/f'evidence_{PHASE}_valid_{b}.csv') for b in BANKS])
    data = data[data.condition.eq('clean')].copy()
    data['joint'] = (data.one_nn + data.linear)/2
    for field in ['one_nn','linear','joint']:
        v = data.pivot(index=KEY, columns='method', values=field)
        d = v[RULES].sub(v.scalar, axis=0).groupby(level=0).mean()
        print(field, d.round(3), sep='\n')
    print('Best worst gain', d.min().idxmax(), round(d.min().max(), 4))


if __name__ == '__main__':
    for b in sys.argv[1:]:
        if b == 'lock':
            for stage in (PHASE, 'syn_overlap'):
                lock(stage, BANKS, RULES)
        elif b == 'rank':
            rank()
        elif b == 'score':
            for stage in (PHASE, 'syn_overlap'):
                score_all(stage, BANKS)
        elif b.startswith('val_'):
            from evidence_valid import check
            check(b[4:], PHASE, RULES)
        else:
            assert b in BANKS
            generate(b)
