"""Fit one keep probability from already observed labels for the two-class variance bound."""
import sys
import numpy as np
import pandas as pd

from direction import mass
from evidence import BANKS, HERE, Evidence, lock, select
from vote_space import rank, score_all

PHASE = 'trust'
RULES = ['keepvote', 'keepnn', 'keepnear']


def hits(xc, raw, ids, y, n_classes, nearest=False):
    # Compute the leave-one-out vote from scratch to exclude diagonal roundoff.
    x = (raw if nearest else xc)[ids]
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    if nearest:
        return y[sim.argmax(axis=0)] == y
    w = np.square(np.maximum(sim, 0).astype(float))
    votes = np.eye(n_classes)[y].T @ w
    return (votes.max(axis=0) > 0) & (votes.argmax(axis=0) == y)


def keep(xc, ids, correct, local):
    if not local:
        return (1+correct.sum())/(2+len(ids))
    q = np.empty(len(xc))
    for left in range(0, len(q), 4096):
        block = slice(left, left+4096)
        v = np.square(np.maximum(xc[block] @ xc[ids].T, 0).astype(float))
        q[block] = (1+v @ correct.astype(float))/(2+v.sum(axis=1))
    return q


def uncertain(u, q):
    # Substitute u=v/(v+d^2) to avoid recomputing the top pair and its variance.
    return (1-q)*u/((1-q)*u+q*(1-u))


class Reliability(Evidence):
    def __init__(self, xc, raw, ask, records):
        super().__init__(xc, ask)
        self.raw = raw
        self.records = records

    def __call__(self, z, ids, rule):
        assert rule in RULES
        u = super().__call__(z, ids, 'feature')
        correct = hits(self.x, self.raw, ids, self.ann, z.shape[1], rule == 'keepnn')
        q = keep(self.x, ids, correct, rule == 'keepnear')
        assert np.all((q > 0) & (q < 1))
        self.records.append(dict(budget=len(ids), method=rule, hits=correct.sum(),
                                 q_mean=np.mean(q), q_min=np.min(q), q_max=np.max(q)))
        return uncertain(u, q)/(1+mass(z, ids))


def run(b, phase, methods):
    rows = []
    def prepare(x, near):
        return lambda xc, ask: Reliability(xc, x, ask, rows)
    select(b, phase, methods, prepare=prepare)
    manifest = pd.read_csv(HERE/f'evidence_{phase}_manifest_{b}.csv')
    t = pd.DataFrame(rows)
    assert t.method.tolist() == np.repeat(manifest.method.to_numpy(), 19).tolist()
    t['condition'] = np.repeat(manifest.condition.to_numpy(), 19)
    t['bank'] = b
    t.to_csv(HERE/f'vote_{phase}_q_{b}.csv', index=False, float_format='%.8f')


if __name__ == '__main__':
    for b in sys.argv[1:]:
        if b == 'lock':
            lock(PHASE, BANKS, RULES)
        elif b == 'rank':
            print('Shortlist', rank(PHASE, RULES))
        elif b == 'score':
            score_all(PHASE, BANKS)
        elif b.startswith('val_'):
            from evidence_valid import check
            check(b[4:], PHASE, RULES)
        elif b.startswith('syn_'):
            key = b[4:]
            if key == 'lock':
                lock('syn_trust', BANKS, [rank(PHASE, RULES)])
            elif key == 'score':
                score_all('syn_trust', BANKS)
            else:
                assert key in BANKS
                run(key, 'syn_trust', [rank(PHASE, RULES)])
        else:
            assert b in BANKS
            run(b, PHASE, RULES)
