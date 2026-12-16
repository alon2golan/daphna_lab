"""Transform only the second cosine of the fixed two-view acquisition rule."""
import sys

import numpy as np

from angular import pilot
from view_average import (ALL, HERE, TwoViews, ViewScreen, cover, inputs, make_kernel, parent,
                          past, lock, report)

ARMS = ['instantf', 'local_cov', 'global_cov']


def features(x, near, method):
    assert method in ARMS[1:] and near.shape == (len(x), 13)
    assert not (near == np.arange(len(x))[:, None]).any()
    residual = x.copy()
    if method == 'local_cov':
        for start in range(0, len(x), 256):
            block = slice(start, start+256)
            residual[block] -= x[near[block]].mean(axis=1)
    residual = residual.astype(np.float64)
    residual -= residual.mean(axis=0)
    cov = residual.T @ residual / len(x)
    del residual
    e, v = np.linalg.eigh(cov)
    assert e.mean() > 0
    w = ((v * np.maximum(e, e.mean()*1.e-6)**(-.25)) @ v.T).astype(np.float32)
    mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    return pilot.unit((x-mu) @ w)


def generate(bank):
    x, _, _, _, y, frozen, _, near, z, _ = inputs(bank)
    assert bank in ALL and (bank == 'imagenet50' or 'cifar100n' in y)
    k = make_kernel(bank, x, frozen, near, z)
    ref = parent(bank)['instantf']
    np.testing.assert_array_equal(ref, np.load(HERE/f'view_average_{bank}.npz')['instantf'])
    paths = {'instantf': ref}
    for m in ARMS[1:]:
        f = features(x, near, m)
        assert f.shape == x.shape and np.isfinite(f).all()
        np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1., atol=2.e-6)
        ids = cover(k, z, m, count=TwoViews(z, f, 'instantf'))
        paths[m] = ids
        del f
        print(bank, m, len(np.setdiff1d(ids[:1400], ref[:1400])), flush=True)
    np.savez_compressed(HERE/f'view_metric_{bank}.npz', **paths)


def history(bank, method):
    if method not in ARMS:
        return past(bank, method)
    return np.load(HERE/f'view_metric_{bank}.npz')[method]


screen = ViewScreen('view_metric', ARMS, history)


if __name__ == '__main__':
    task = sys.argv[1]
    if task in ['lock', 'valid', 'test']:
        lock(screen.stem, ARMS)
        if task != 'lock':
            screen.run(task == 'valid')
        if task == 'test':
            report(screen)
    elif task == 'fit':
        screen.fit(sys.argv[2], *map(int, sys.argv[3:]))
    elif task == 'mlp':
        screen.report()
    else:
        generate(task)
