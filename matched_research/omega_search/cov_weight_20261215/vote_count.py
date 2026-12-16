"""Separate unequal chances to vote from the importance of the winning class."""
import sys

import numpy as np
from evidence import BANKS, Evidence, lock, margin_weight, select
from direction import mass
from vote_space import rank, score_all

RULES = ['classmean', 'shrinkmean', 'winner']
PHASE = 'counts'


def adjust(totals, squares, counts, rule, u=None):
    counts = np.asarray(counts, dtype=float)
    r = counts.mean()
    assert r > 0 and counts.shape == (len(totals),)
    if rule == 'winner':
        if u is None:
            u = margin_weight(totals, squares)
        leader = totals.argmax(axis=0)
        have_votes = totals[leader, np.arange(len(leader))] > 0
        return u*np.where(have_votes, 2*r/(counts[leader]+r), 1.)
    if rule == 'classmean':
        denom = np.maximum(1, counts)
    elif rule == 'shrinkmean':
        denom = counts+r
    else:
        raise ValueError(rule)
    scale = 1/denom[:, None]
    return margin_weight(totals*scale, squares*scale**2)


class Counts(Evidence):
    def __call__(self, z, ids, rule):
        u = super().__call__(z, ids, 'feature')
        counts = np.bincount(self.ann, minlength=z.shape[1])
        return adjust(self.totals, self.square, counts, rule, u)/(1+mass(z, ids))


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
        else:
            assert b in BANKS
            select(b, PHASE, RULES, Counts)
