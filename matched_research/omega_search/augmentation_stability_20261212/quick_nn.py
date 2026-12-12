"""Evaluate every available frozen selection with an independent canonical 1NN."""
import csv
import json
import sys

import numpy as np

from features import CACHE, ROOT, digest


METHODS = ('unit', 'neighbor', 'flip', 'permuted', 'maxherding', 'uherding', 'released_uherding', 'typiclust')


def frozen_order(inputs, bank, method, tag, manifest, rows, observed):
    if method == 'maxherding' or (method == 'uherding' and f'uherding_{tag}.npy' in manifest['orders']):
        name = 'maxherding.npy' if method == 'maxherding' else f'uherding_{tag}.npy'
        path = inputs / 'base_orders' / name
        assert digest(path) == manifest['orders'][name]
        return path, np.load(path)
    stem = f'{method}_{tag}' if method in ('released_uherding', 'uherding') else method
    path = ROOT / bank / 'orders' / (stem + '.npz')
    if not path.is_file():
        return path, None
    with np.load(path) as data:
        ids = data['local']
        np.testing.assert_array_equal(rows[ids], data['rows'])
        if 'known' in data:
            np.testing.assert_array_equal(observed[ids], data['known'])
    return path, ids


def main(bank):
    inputs = CACHE / 'shared' / bank
    meta = json.loads((inputs / 'manifest.json').read_text())
    dest = ROOT / bank / 'nearest.csv'
    load = lambda name: np.load(inputs / (name + '.npy'))
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    if bank == 'cifar':
        np.testing.assert_array_equal(load('full_clean'), load('official_clean'))
        np.testing.assert_array_equal(load('official_human'), load('cifar100n_0'))
        assert digest(inputs / 'official_human.npy') == meta['annotations']['cifar100n_0']
    x, test = unit(load('canonical')), unit(load('test'))
    truth, rows = load('truth'), load('eligible')
    records = []
    for method in METHODS:
        last_path, nearest = None, None
        for tag, label_hash in meta['annotations'].items():
            y = load(tag)[rows]
            path, hist = frozen_order(inputs, bank, method, tag, meta, rows, y)
            if hist is None:
                continue
            if path != last_path:
                assert len(hist) == len(set(hist)) == 1400 and min(hist) >= 0 and max(hist) < len(x)
                nearest = {b: np.empty(len(test), int) for b in range(100, 1401, 100)}
                for i in range(0, len(test), 256):
                    slab = test[i:i + 256] @ x[hist].T
                    for b, idx in nearest.items():
                        idx[i:i + 256] = hist[slab[:, :b].argmax(1)]
                last_path = path
            condition, draw = tag.split('_')
            for budget, idx in nearest.items():
                records.append(dict(bank=bank, method=method, condition=condition, draw=int(draw), seed=0,
                                    budget=budget, annotation_sha256=label_hash, test_count=len(test),
                                    one_nn=100*np.mean(y[idx] == truth)))
    tmp = dest.with_suffix('.pending')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(dest)


if __name__ == '__main__':
    main(sys.argv[1])
