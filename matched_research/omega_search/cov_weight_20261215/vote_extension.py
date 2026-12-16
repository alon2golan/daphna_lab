"""Extend the same vote conflict rule to each synthetic annotation vector."""
import sys

from evidence import BANKS, lock, select
from vote_space import prepare, score_all

PHASE = 'syn_conflict'

if __name__ == '__main__':
    for b in sys.argv[1:]:
        if b == 'lock':
            lock(PHASE, BANKS, ['conflict'])
        elif b == 'score':
            score_all(PHASE, BANKS)
        else:
            assert b in BANKS
            select(b, PHASE, ['conflict'], prepare=prepare)
