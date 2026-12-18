"""Replay each dashboard history with three preselected classifiers. No acquisition changes."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from common import P, ROOT, TASKS, checked, arr, read, key, get, history
from benchmark import write

HERE = Path(__file__).resolve().parent


def corrected(x, proto):
    """Woodbury solve for (I + .01 * dimension * class covariance)^-1 proto."""
    n, dim = x.shape
    if n == 1:
        return proto
    residual = x - x.mean(0)
    gram = (residual @ residual.T).astype(np.float64)
    gram.flat[::n+1] += n/(.01*dim)
    coef = solve(gram, (residual @ proto).astype(np.float64), assume_a='pos', check_finite=False)
    return proto - coef.astype(x.dtype) @ residual


def classify(maps, ids, y, budget, classes):
    labels, sizes = np.unique(y, return_counts=True)
    order = ids[np.argsort(y, kind='stable')]
    offsets = sizes.cumsum() - sizes
    r = np.float32(budget/(budget + 30*classes))

    def scores(k, adjust=False):
        bank, query = maps[k]
        support = bank[order]
        sums = np.add.reduceat(support, offsets, axis=0)
        prototypes = sums / np.linalg.norm(sums, axis=1, keepdims=True).clip(min=1e-12)
        if not adjust:
            return query @ prototypes.T
        adjusted = np.stack([corrected(support[i:i+n], p) for i,n,p in zip(offsets, sizes, prototypes)])
        both = query @ np.concatenate([prototypes,adjusted]).T
        return np.split(both, 2, axis=1)

    g, gd = scores(0, True)
    _, ld = scores(50, True)
    return dict(local75=labels[scores(75).argmax(1)],
                blend30=labels[((1-r)*scores(13)+r*g).argmax(1)],
                class_cov=labels[((1-r)*ld+r*gd).argmax(1)])


def chooser(b, c, el):
    npc = P/'classifier_grid_20261212/npc'/b
    kept = arr(npc/'retained'/(c+'.npz'),read(npc/'manifest.json')['retained_sha256'][c])
    orders = {m:get(b,m) for m in ('maxherding','probcover')}
    orders['random'] = np.random.default_rng(0).permutation(len(el))
    orders['uherding'] = get(b,'uherding_'+c)
    np.testing.assert_array_equal(orders['uherding'][:2000], np.load(ROOT/(b+'_initial.npz'))[c])

    def select(method, budget):
        if method != 'npc':
            return orders[method][:budget]
        if budget <= 2000:
            return kept['local_'+str(budget)]
        with np.load(history(b,f'npc_{c}_{budget}')) as entry:
            assert len(entry['acquired']) == budget
            np.testing.assert_array_equal(entry['acquired'][entry['mask']], entry['ids'])
            return entry['ids']
    return select


def evaluate(b, c):
    start = time.monotonic()
    m, el = checked(b)
    annotation = arr(*m['annotations'][c])
    truth = arr(Path(m['view'])/'test_targets.npy', m['test_targets_sha256'])
    maps = {}
    for k in (0, 13, 50, 75):
        matrix = np.load(HERE/'cache'/b/f'{k}.npy', mmap_mode='r')
        assert len(matrix) == len(el) + len(truth)
        maps[k] = (matrix[:len(el)], matrix[len(el):])
    select = chooser(b,c,el)
    with (HERE/'roster.csv').open() as file:
        rows = [row for row in csv.DictReader(file) if row['bank']==b and row['condition']==c]
    assert {row['method'] for row in rows} == {'npc','probcover','uherding','maxherding','random'}
    output = HERE/'results'/f'{b}_{c}.csv'
    done = []
    for row in rows:
        n = int(row['budget'])
        ids = select(row['method'],n)
        assert 0 < len(ids) == len(np.unique(ids)) == int(row['fitted_count']) <= n
        assert ids.min()>=0 and ids.max()<len(el)
        y = annotation[el[ids]]
        assert row['seed'] == row['draw'] == '0' and int(row['test_count']) == len(truth)
        assert row['annotation_sha256'] == m['annotations'][c][1]
        assert key(el[ids],y) == row['membership_key'],row
        pred = classify(maps, ids, y, n, 50 if b=='imagenet50' else 100)
        done.append(dict(**row,**{k:int((v==truth).sum()) for k,v in pred.items()}))
        if len(done)%20 == 0:
            print(b,c,len(done),'of',len(rows), round(time.monotonic()-start,1))
    write(output, done)
    print(b,c,len(done),'complete', round(time.monotonic()-start,1))


if __name__ == '__main__':
    evaluate(*TASKS[int(sys.argv[1])])
