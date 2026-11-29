"""A target weight proportional to the mass sharing its nearest acquired annotation."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from pilot import NATIVE_GEOMETRY, load_inputs


def run(bank, archive, human, output):
    train, test, truth, labels = load_inputs(bank, archive, human)
    eligible = np.load(archive / 'inputs/eligible.npy')
    geo = archive / 'geometry.py'
    if hashlib.sha256(geo.read_bytes()).hexdigest() != NATIVE_GEOMETRY:
        raise ValueError('Selector differs from the native study')
    spec = importlib.util.spec_from_file_location('native_geometry', geo)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    with output.open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('pool_seed','condition','budget','method','one_nn_percent','shared_anchor_probability',
                         'order_sha256'))
        for seed in (20261129, 20261130, 20261201):
            pool = np.sort(np.random.default_rng(seed).choice(eligible, 5000, replace=False))
            features = train[pool]
            matrix = np.exp(-np.maximum(0., 2 - 2 * (features @ features.T)))
            np.fill_diagonal(matrix, 1.)
            test_sim = test @ features.T
            ref, _ = native.dense_select(matrix, [], None, 2000, np.ones(len(pool)))
            for method in ('maxherding', 'concentration'):
                acquired = ref[:100].copy()
                for budget in range(100, 2001, 100):
                    if method == 'maxherding':
                        acquired = ref[:budget]
                    elif budget > 100:
                        chosen, _ = native.dense_select(matrix, acquired, None, 100, mass[owner])
                        acquired = np.r_[acquired, chosen]
                    owner = np.argmax(matrix[acquired], axis=0)
                    mass = np.bincount(owner, minlength=budget) / len(pool)
                    concentration = mass @ mass
                    near = pool[acquired[np.argmax(test_sim[:, acquired], axis=1)]]
                    digest = hashlib.sha256(pool[acquired].astype('<i8').tobytes()).hexdigest()
                    for condition, observed in labels.items():
                        acc = np.mean(observed[near] == truth) * 100
                        writer.writerow((seed, condition, budget, method, acc, concentration, digest))
            out.flush()
            print('Complete pool', seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'archive', 'human', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.bank, args.archive, args.human, args.output)
