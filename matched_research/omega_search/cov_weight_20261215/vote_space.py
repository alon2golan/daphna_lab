"""Only the geometry of the votes, or the definition of the leading class, changes."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from evidence import HERE, BANKS, Evidence, cases, centered, inputs, lock, pilot, select, validation
from direction import mass

RULES = ['localvote', 'globalvote', 'conflict']
PHASE = 'space'


def covariance_space(x, near, val=None):
    path = Path(__file__).resolve().parents[2]/'local_evidence'/'geometry.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '26905f77c39304926147b7af7b256bc720e00be8cb9eed79ce901339973399b0'
    spec = importlib.util.spec_from_file_location('local_geometry', path)
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    if near is not None:
        assert near.shape == (len(x), 13)
        assert not (near == np.arange(len(x))[:, None]).any()
    center = x.mean(axis=0, dtype=float)
    mapped, held = geometry.transform(x, x[:0] if val is None else val, near)
    def normalize(a):
        return np.ascontiguousarray(pilot.unit(a-center), dtype=np.float32)
    return normalize(mapped), normalize(held) if val is not None else None


class VoteSpace(Evidence):
    def __init__(self, x, raw, ask, cache):
        super().__init__(x, ask)
        self.raw = raw
        self.cache = cache
        self.best = None

    def __call__(self, z, ids, rule):
        new = ids[len(self.ann):]
        if rule in ('localvote', 'globalvote'):
            self.x = self.cache(rule)
        u = super().__call__(z, ids, 'feature')
        if rule == 'conflict':
            # Preserve the oldest selected example on an exact tie.
            sim = self.raw[new] @ self.raw.T
            j = np.arange(len(z))
            nearest = sim.argmax(axis=0)
            scores = sim[nearest, j]
            if self.best is None:
                self.best = np.full(len(z), -np.inf)
                self.pred = np.zeros(len(z), int)
            better = scores > self.best
            self.pred[better] = self.ann[-len(new):][nearest[better]]
            self.best[better] = scores[better]
            u[self.totals.argmax(axis=0) != self.pred] = 1
        elif rule not in ('localvote', 'globalvote', 'times'):
            raise ValueError(rule)
        return u/(1+mass(z, ids))


def prepare(x, near):
    computed = {}
    def cache(rule):
        if rule not in computed:
            computed[rule] = covariance_space(x, near if rule == 'localvote' else None)[0]
        return computed[rule]
    return lambda xc, ask: VoteSpace(xc, x, ask, cache)


def rank(phase=PHASE, rules=RULES):
    from noise_report import KEY
    data = pd.concat([pd.read_csv(HERE/f'evidence_{s}_valid_{b}.csv')
                      for s in ('blend', phase) for b in BANKS], ignore_index=True)
    data = data[data.method.isin(['times', *rules]) & data.condition.eq('clean')].copy()
    assert len(data) == 14*len(BANKS)*(1+len(rules))
    data['joint'] = (data.one_nn+data.linear)/2
    for field in ['one_nn', 'linear', 'joint']:
        p = data.pivot(index=KEY, columns='method', values=field)
        assert not p.isna().any().any()
        diff = p[rules].sub(p.times, axis=0).groupby(level=0).mean()
        print(field, diff.round(3), sep='\n')
    return diff.min(axis=0).idxmax()


def score_all(phase, banks):
    from evidence_score import score
    pins = pd.read_csv(HERE/f'evidence_{phase}_lock.csv')
    df = pd.DataFrame([row for b in banks for row in score(b, phase)])
    assert len(df) == 20*len(pins) and set(pins.bank) == set(banks)
    assert not df.duplicated(['bank', 'condition', 'method', 'budget']).any()
    df.to_csv(HERE/f'evidence_{phase}_trials.csv', index=False, float_format='%.7f')


if __name__ == '__main__':
    for b in sys.argv[1:]:
        if b == 'lock':
            lock(PHASE, BANKS, RULES)
        elif b == 'rank':
            print('Shortlist', rank())
        elif b == 'score':
            score_all(PHASE, BANKS)
        elif b.startswith('val_'):
            from evidence_valid import check
            check(b[4:], PHASE, RULES)
        else:
            assert b in BANKS
            select(b, PHASE, RULES, prepare=prepare)
