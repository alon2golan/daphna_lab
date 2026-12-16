"""Average at a different point inside the fixed two-view CovHerding weight."""
import hashlib
import sys

import numpy as np
import pandas as pd

from angular import centered, parent
from class_report import stats
from cover_chance import cover
from mass_balance import ALL, BANKS, HERE, KEY, PAIR, Screen, inputs, make_kernel, sha
from mass_shrink import history as past

RULES = ['joint_cos', 'separate']
ARMS = ['instantf', *RULES]


class TwoViews:
    def __init__(self, z, f, method, graph_scale=None, feature_scale=None):
        assert method in ARMS and len(z) == len(f)
        self.z = np.ascontiguousarray(z, dtype=np.float64)
        self.f = np.ascontiguousarray(f, dtype=np.float32)
        self.method = method
        self.graph_scale, self.feature_scale = graph_scale, feature_scale
        self.graph = np.zeros(len(z))
        self.feature = np.zeros(len(z))
        self.weights = np.full(len(z), 100000, dtype=np.int64)

    def update(self, i):
        a = self.z @ self.z[i]
        b = (self.f @ self.f[i]).astype(float)
        if self.method == 'separate':
            self.graph += a*a
            self.feature += b*b
            w = 50000/(1+self.graph) + 50000/(1+self.feature)
        elif self.graph_scale is not None:
            assert self.method == 'instantf'
            b2 = b*b if self.feature_scale is None else self.feature_scale[i]*(b*b)
            self.graph += (self.graph_scale[i]*(a*a)+b2)/2
            w = 100000/(1+self.graph)
        else:
            self.graph += ((a+b)/2)**2 if self.method == 'joint_cos' else (a*a+b*b)/2
            w = 100000/(1+self.graph)
        new = np.rint(w).astype(np.int64)
        assert new.min() > 0 and np.all(new <= self.weights)
        self.weights = new
        return new


def generate(bank):
    x, _, _, _, y, frozen, _, near, z, _ = inputs(bank)
    assert bank in ALL and (bank == 'imagenet50' or 'cifar100n' in y)
    k = make_kernel(bank, x, frozen, near, z)
    f = centered(x)
    base = parent(bank)['instantf']
    paths = {}
    for method in ARMS:
        ids = cover(k, z, method, count=TwoViews(z, f, method))
        if method == 'instantf':
            np.testing.assert_array_equal(ids, base)
        paths[method] = ids
        print(bank, method, len(np.setdiff1d(ids[:1400], base[:1400])), flush=True)
    np.savez_compressed(HERE/f'view_average_{bank}.npz', **paths)


def history(bank, method):
    if method not in ARMS:
        return past(bank, method)
    return np.load(HERE/f'view_average_{bank}.npz')[method]


def lock(stem='view_average', arms=ARMS):
    rows = []
    for b in ALL:
        ref = parent(b)['instantf']
        paths = np.load(HERE/f'{stem}_{b}.npz')
        for m in arms:
            a = paths[m]
            assert len(a) == len(np.unique(a)) == 2000 and a[0] == ref[0]
            if m == 'instantf':
                np.testing.assert_array_equal(a, ref)
            rows.append(dict(bank=b, method=m, digest=sha(a),
                             changed_1400=len(np.setdiff1d(a[:1400], ref[:1400]))))
    data = pd.DataFrame(rows).to_csv(index=False).encode()
    path = HERE/f'{stem}_lock.csv'
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


class ViewScreen(Screen):
    def validation_order(self, t):
        a = t[t.condition.eq('clean') & t.bank.isin(BANKS)].pivot(index=KEY, columns='method', values='one_nn')
        assert len(a) == 42 and a.notna().all().all()
        rules = self.new[1:]
        delta = a[rules].sub(a.instantf, axis=0).groupby(level='bank').mean()
        rank = sorted(rules, key=lambda m: (-delta[m].min(), -delta[m].mean(), rules.index(m)))
        print('Clean validation vs fixed mix', delta.round(4), rank)
        return rank[0]


screen = ViewScreen('view_average', ARMS, history)


def report(study=screen):
    chosen = study.choice()
    rules = study.new[1:]
    t = pd.read_csv(HERE/f'{study.stem}_trials.csv')
    old = pd.concat([pd.read_csv(HERE/p) for p in ['vote_online.csv', 'vote_other.csv']])
    matched = old.merge(t, on=PAIR, validate='one_to_one')
    assert len(matched) == len(old) == 980
    np.testing.assert_allclose(matched.one_nn_x, matched.one_nn_y, atol=1.e-6)
    dim = pd.read_csv(HERE/'mass_shrink_trials.csv').query("method=='dimension'")
    assert len(t.merge(dim, on=KEY+['seed','annotation_sha256'], validate='many_to_one')) == 4900
    wide = pd.concat([t, dim]).pivot(index=KEY, columns='method', values='one_nn').reset_index()
    delta = pd.DataFrame(stats(wide, '1NN', rules, ['instantf','dimension'], [1400,2000]))
    delta.to_csv(HERE/f'{study.stem}_delta.csv', index=False, float_format='%.7f')
    d = pd.read_csv(HERE/f'{study.stem}_summary.csv')
    test = pd.concat([d, delta]).query("limit==1400 and condition=='clean' and bank in @BANKS")
    print(test[test.reference.isin(['originals','instantf','dimension'])].pivot(
          index=['bank','method'], columns='reference', values=['wins','mean_pp']).round(3))
    against = test[test.method.eq(chosen) & test.reference.eq('originals')]
    val = pd.read_csv(HERE/f'{study.stem}_validation.csv')
    v = val[val.condition.eq('clean') & val.bank.isin(BANKS)].pivot(index=KEY, columns='method', values='one_nn')
    valid = (v[chosen]-v.instantf).groupby(level='bank').mean().gt(0).all()
    parent_gain = test[test.method.eq(chosen) & test.reference.eq('instantf')].mean_pp.mean()
    assert len(against) == 3
    print('MLP', chosen, valid or (against.wins.ge(12).all() and against.mean_pp.ge(.50).all() and parent_gain>0))


if __name__ == '__main__':
    task = sys.argv[1]
    if task == 'lock':
        lock()
    elif task == 'valid':
        lock()
        screen.run(True)
    elif task == 'test':
        lock()
        screen.run(False)
        report()
    elif task == 'fit':
        screen.fit(sys.argv[2], *map(int, sys.argv[3:]))
    elif task == 'mlp':
        screen.report()
    else:
        generate(task)
