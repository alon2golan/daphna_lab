"""Count graph overlap beyond one representative. No annotations enter acquisition."""
import hashlib
import sys
import numpy as np
import pandas as pd

from cover_chance import cover
from mass_balance import ALL, BANKS, HERE, KEY, Screen, inputs, make_kernel, sha
from mass_shrink import history as earlier
from class_report import stats

RULES = ['skip_owner', 'skip_largest', 'repeats']


class Discount:
    def __init__(self, k, z, rule):
        assert rule in ['now3', *RULES]
        self.k, self.rule = k, rule
        self.z = np.ascontiguousarray(z, dtype=np.float64)
        self.total = np.zeros(len(z))
        self.excluded = np.zeros(len(z))
        self.best = np.zeros(len(z), dtype=np.int64)
        self.weights = np.full(len(z), 100000, dtype=np.int64)

    def update(self, i):
        p = np.square(self.z @ self.z[i])
        self.total += p
        if self.rule == 'skip_owner':
            row = slice(*self.k.indptr[i:i+2])
            targets, credit = self.k.indices[row], self.k.data[row]
            new = credit > self.best[targets]
            changed = targets[new]
            self.best[changed] = credit[new]
            self.excluded[changed] = p[changed]
        elif self.rule == 'skip_largest':
            np.maximum(self.excluded, p, out=self.excluded)
        elif self.rule == 'repeats':
            # Clip only roundoff at unit cosine when interpreting p as a probability.
            self.excluded += (1-self.excluded)*np.minimum(1., p)
        residual = self.total - self.excluded
        assert residual.min() >= -1.e-12
        new = np.rint(100000/(1+residual)).astype(np.int64)
        assert new.min() > 0 and np.all(new <= self.weights)
        self.weights = new
        return new


def generate(b):
    x, _, _, _, y, ball, _, near, z, _ = inputs(b)
    assert b == 'imagenet50' or 'cifar100n' in y
    k = make_kernel(b, x, ball, near, z)
    paths = {}
    for rule in ['now3', *RULES]:
        ids = cover(k, z, rule, count=Discount(k, z, rule))
        if rule == 'now3':
            np.testing.assert_array_equal(ids, earlier(b, rule))
        paths[rule] = ids
        print(b, rule, len(np.setdiff1d(ids[:1400], paths['now3'][:1400])), flush=True)
    np.savez_compressed(HERE/f'redundancy_{b}.npz', **paths)


def lock():
    rows = []
    for b in ALL:
        paths = np.load(HERE/f'redundancy_{b}.npz')
        np.testing.assert_array_equal(paths['now3'], earlier(b, 'now3'))
        for m in ['now3', *RULES]:
            a = paths[m]
            assert len(np.unique(a)) == len(a) == 2000 and a[0] == paths['now3'][0]
            rows.append(dict(bank=b, method=m, order_digest=sha(a)))
    blob = pd.DataFrame(rows).to_csv(index=False).encode()
    file = HERE/'redundancy_lock.csv'
    if file.exists():
        assert file.read_bytes() == blob
    else:
        file.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b, m):
    if m not in RULES:
        return earlier(b, m)
    pins = pd.read_csv(HERE/'redundancy_lock.csv').set_index(['bank','method'])
    a = np.load(HERE/f'redundancy_{b}.npz')[m]
    assert pins.loc[(b, m), 'order_digest'] == sha(a)
    return a


screen = Screen('redundancy', RULES, history)


def review():
    candidate = screen.choice()
    base = pd.read_csv(HERE/'mass_shrink_trials.csv').query("method=='dimension'")
    trials = pd.read_csv(HERE/'redundancy_trials.csv')
    side = trials.merge(base, on=KEY, validate='many_to_one')
    assert len(side) == 4900 and side.annotation_sha256_x.eq(side.annotation_sha256_y).all()
    table = pd.concat([trials, base]).pivot(index=KEY, columns='method', values='one_nn').reset_index()
    delta = pd.DataFrame(stats(table, '1NN', RULES, ['dimension'], [1400,2000]))
    delta.to_csv(HERE/'redundancy_delta.csv', index=False, float_format='%.7f')
    results = pd.read_csv(HERE/'redundancy_summary.csv')
    clean = results.query("limit==1400 and condition=='clean' and method==@candidate and bank in @BANKS")
    ref = clean[clean.reference.eq('originals')]
    parent = clean[clean.reference.eq('now3')]
    assert len(parent) == len(ref) == 3
    qualified = ref.wins.ge(12).all() and ref.mean_pp.ge(.50).all() and parent.mean_pp.gt(0).all()
    val = pd.read_csv(HERE/'redundancy_validation.csv')
    v = val.query("condition=='clean' and bank in @BANKS").pivot(index=KEY, columns='method', values='one_nn')
    improved = (v[candidate]-v.now3).groupby(level='bank').mean().gt(0).all()
    print('Validation winner', candidate, 'MLP', qualified or improved)


if __name__ == '__main__':
    task = sys.argv[1]
    if task == 'lock':
        lock()
    elif task == 'valid':
        screen.run(True)
    elif task == 'test':
        screen.run(False)
        review()
    elif task == 'fit':
        screen.fit(sys.argv[2], *map(int, sys.argv[3:]))
    elif task == 'mlp':
        screen.report()
    else:
        generate(task)
