"""Brute-force weighted coverage, independent eigenvalue and frozen-assignment tests."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from view_average import (ALL, HERE, KEY, PAIR, TwoViews, lock, cover, screen)
import view_metric
import view_volume


def unit(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def literal():
    rng = np.random.default_rng(3402)
    for n in [17, 31, 61]:
        x = unit(rng.normal(size=(n, 8))).astype('f')
        z = unit(rng.normal(size=(n, 4)))
        near = np.argsort(-(x@x.T), axis=1)[:, 1:14]
        for m in view_metric.ARMS[1:]:
            f = view_metric.features(x, near, m)
            d = x.copy() if m == 'global_cov' else x-x[near].mean(axis=1)
            values, u = np.linalg.eigh(np.cov(d.T, bias=True))
            w = (u * np.maximum(values, values.mean()*1.e-6)**(-.25)) @ u.T
            np.testing.assert_allclose(f, unit((x-x.mean(0, dtype=float))@w), atol=1.e-6)
        mat = rng.integers(0, 7, size=(n, n), dtype=np.int32)
        np.fill_diagonal(mat, 10)
        h = rng.uniform(.25, 2., size=n)
        for method in [*screen.new, *view_volume.ARMS[1:]]:
            ids = []
            k = csr_matrix(mat)
            def counter():
                if method in screen.new:
                    return TwoViews(z, x, method)
                return TwoViews(z, x, 'instantf', h, h if method=='both_scale' else None)
            src = counter()
            best = np.zeros(n, dtype=np.int64)
            for _ in range(n-2):
                a, b = z@z[ids].T, (x@x[ids].T).astype(float)
                left, right = (a*a).sum(1), (b*b).sum(1)
                base = 1/(1+(left+right)/2)
                last = .5/(1+left)+.5/(1+right)
                gap = (left-right)**2/(2*(1+left)*(1+right)*(2+left+right))
                np.testing.assert_allclose(last, base+gap)
                if method in screen.new:
                    v = dict(instantf=base, joint_cos=1/(1+(((a+b)/2)**2).sum(1)), separate=last)[method]
                    assert (v >= base-1.e-12).all()
                else:
                    left = (a*a) @ h[ids]
                    if method=='both_scale':
                        right = (b*b) @ h[ids]
                    v = 1/(1+(left+right)/2)
                np.testing.assert_allclose(100000*v, src.weights, atol=.55, rtol=0)
                gain = np.maximum(mat-best, 0) @ src.weights
                gain[ids] = -1
                chosen = gain.argmax()
                ids.append(chosen)
                src.update(chosen)
                best = np.maximum(mat[chosen], best)
            got = cover(k, z, method, limit=n-2, count=counter())
            np.testing.assert_array_equal(got, ids)
    print('Verified the two averaging identities, local and global projections and dense greedy checks')


def check():
    literal()
    tables = []
    for s in (screen, view_metric.screen, view_volume.screen):
        lock(s.stem, s.new)
        s.choice()
        d = pd.read_csv(HERE/f'{s.stem}_trials.csv')
        assert len(d)==4900 and not d.duplicated(KEY+['method']).any()
        assert d.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
        for b in ALL:
            for m in s.new:
                a, ref = s.history(b, m), s.history(b, 'now3')
                records = d[d.bank.eq(b) & d.method.eq(m)]
                for n, t in records.groupby('budget'):
                    assert t.changed.eq(len(np.setdiff1d(a[:n], ref[:n]))).all()
        tables.append(d)
    for panel in tables[1:]:
        both = tables[0].merge(panel, on=PAIR, validate='one_to_one')
        assert len(both)==2940
        np.testing.assert_allclose(both.one_nn_x, both.one_nn_y)
    print('Verified 5,880 control pairs and all budget memberships relative to Immediate discount')


if __name__ == '__main__':
    check()
