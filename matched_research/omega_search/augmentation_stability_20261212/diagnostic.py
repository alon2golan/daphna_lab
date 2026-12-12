"""Post-hoc train-only measurement on already fixed acquisition orders."""
import csv
import json
import sys

import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score

from acquire import geometry, stock_query, unit, update
from features import CACHE, ROOT


def diagnostic(bank):
    inputs = CACHE / 'shared' / bank
    eligible = np.load(inputs / 'eligible.npy')
    clean = np.load(inputs / 'full_clean.npy')
    if bank == 'cifar':
        np.testing.assert_array_equal(clean, np.load(inputs / 'official_clean.npy'))
    truth = clean[eligible]
    kernel, canonical, edges, near = geometry(bank)
    flip = unit(np.load(CACHE / bank / 'flipped.npy'))
    adjacency = sparse.load_npz(CACHE / bank / 'edges.npz')
    actual = np.load(ROOT / bank / 'orders' / 'flip.npz')['local']
    trace = json.loads((ROOT / bank / 'flip_audit.json').read_text())['trace']
    query, released, _ = stock_query()
    n = len(canonical)
    out = []
    for b in (100, 400, 800, 1400):
        history = actual[:b - 100]
        proposal = np.asarray(query(released, None, edges, history, np.ones(n)))
        centers = np.r_[history, proposal]
        owner = np.full(n, -1)
        mirrored = owner.copy()
        update(centers, np.zeros(n, np.float32), owner, kernel=kernel)
        update(centers, np.zeros(n, np.float32), mirrored, encoded=flip)
        stable = owner == mirrored
        np.testing.assert_allclose(stable.mean(), trace[b // 100 - 1]['stable_fraction'])
        available = np.asarray(adjacency[history].sum(axis=0)).ravel() == 0
        available[proposal] = False
        agreement13 = np.mean(owner[near] == owner[:, None], axis=1)
        matches = truth == truth[owner]
        s = available & stable
        u = available & ~stable
        auc = lambda rank: roc_auc_score(matches[available], rank[available]) if np.unique(matches[available]).size == 2 else np.nan
        out.append(dict(bank=bank, budget=b, targets=int(available.sum()),
                        stable=int(s.sum()), stable_matches=int(matches[s].sum()),
                        unstable=int(u.sum()), unstable_matches=int(matches[u].sum()),
                        flip_auc=auc(stable), neighbor13_auc=auc(agreement13)))
    with (ROOT / bank / 'assignment_diagnostic.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)


if __name__ == '__main__':
    diagnostic(sys.argv[1])
