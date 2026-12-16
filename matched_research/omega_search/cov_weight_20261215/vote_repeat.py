"""Check if original draw differences persist on 200 paired draws of label-independent curves."""
import hashlib
import sys

import numpy as np
import pandas as pd

from evidence import BANKS, HERE, inputs, pilot
from immediate_noise import METHODS, REPS, BUDGETS, transitions, full_draws, matrix, score
from vote_overlap import RULES


def run(b):
    x, test, truth, eligible, y, _, _, _, _, ann = inputs(b)
    assert b == 'imagenet50' or 'cifar100n' in y
    classes = 50 if b == 'imagenet50' else 100
    clean = np.load(pilot.local(ann['clean'][0])).astype(int)
    np.testing.assert_array_equal(y['clean'], clean[eligible])
    successor = transitions(b, clean)
    frozen = np.load(HERE/f'fixed_noise_{b}.npz')
    old = pd.read_csv(HERE/f'fixed_noise_{b}.csv')
    pins = pd.read_csv(HERE/f'noise_hash_{b}.csv').set_index('condition')
    compare = pd.concat([pd.read_csv(HERE/f'evidence_{s}_trials.csv') for s in ('overlap','syn_overlap')]
                        + [pd.read_csv(HERE/'cv_trials.csv').query('method=="scalar"'),
                           pd.read_csv(HERE/'vote_online.csv')])
    compare = compare[compare.bank.eq(b)].set_index(['condition','method','budget'])
    hist = {}
    idx = {}
    for m in [*RULES, 'scalar','instantf']:
        phase = 'cv_pilot' if m == 'scalar' else 'evidence_overlap'
        other = 'cv_extra' if m == 'scalar' else 'evidence_syn_overlap'
        if m == 'instantf':
            ids = np.load(HERE/f'vote_online_{b}.npz')['ids']
        else:
            base = np.load(HERE/f'{phase}_{b}.npz')
            syn = np.load(HERE/f'{other}_{b}.npz')
            ids = base['clean_'+m]
            for c in y:
                np.testing.assert_array_equal(ids, (syn if c.startswith(('sym','asym')) else base)[c+'_'+m])
        idx[m] = eligible[ids]
        path = test @ x[ids].T
        for n in BUDGETS:
            h = matrix(path[:,:n].argmax(axis=1), truth.astype(int), classes, n)
            hist[m,n] = h.astype(np.int32)
            for c in y:
                row = compare.loc[c,m,n]
                labels = y[c][ids[:n]]
                assert row.membership_key == pilot.membership(idx[m][:n], labels)
                assert row.annotation_sha256 == ann[c][1]
                assert abs(score(h, labels)-row.one_nn) < 1e-5
    per_budget, summary = [], []
    for c in y:
        fresh = c.startswith(('sym','asym'))
        if fresh:
            draws, rho = full_draws(b, clean, successor, c)
            assert hashlib.sha256(draws.tobytes()).hexdigest() == pins.loc[c].sha256
        ref = old[old.condition.eq(c)]
        observed, expected, sims = {}, {}, {}
        for m in ('probcover','plain','fine_pc','maxherding','now3'):
            records = ref[ref.method.eq(m)].sort_values('budget')
            observed[m], expected[m] = records.observed.to_numpy(), records.expected.to_numpy()
            sims[m] = frozen[c][METHODS.index(m)]
            np.testing.assert_allclose(sims[m].mean(1), records.simulated, atol=1e-6)
        for m in idx:
            observed[m] = np.array([compare.loc[c,m,n].one_nn for n in BUDGETS])
            exp, trials = [], []
            for i,n in enumerate(BUDGETS):
                if fresh:
                    h = hist[m,n]
                    a = compare.loc['clean',m,n].one_nn
                    flip = (100-a)/(classes-1) if c.startswith('sym') else score(h, successor[idx[m][:n]])
                    exp.append((1-rho)*a+rho*flip)
                    trials.append(score(h,draws[:,idx[m][:n]]))
                else:
                    exp.append(observed[m][i])
                    trials.append([observed[m][i]])
                per_budget.append(dict(bank=b, condition=c, budget=n, method=m, observed=observed[m][i],
                                       expected=exp[-1], simulated=np.mean(trials[-1]), reps=len(trials[-1])))
            expected[m] = np.asarray(exp)
            sims[m] = np.asarray(trials)
        # Choose the reference on expected accuracies, once per budget, never on individual draws.
        names = ['maxherding','plain','fine_pc']
        if b != 'imagenet50':
            names.append('probcover')
        which = np.argmax(np.stack([expected[m] for m in names]),axis=0)
        for d in (expected,observed,sims):
            d['fixed'] = np.stack([d[m] for m in names])[which, np.arange(20)]
        pairs = [(m,r) for m in [*idx,'now3'] for r in ['fixed',*names,'scalar'] if m != r]
        if b == 'byol':
            pairs += [('probcover','fine_pc')]
        for m,r in pairs:
            difference = (expected[m]-expected[r])[:14]
            original = (observed[m]-observed[r])[:14]
            delta = (sims[m]-sims[r])[:14].mean(axis=0)
            assert len(delta) == (REPS if fresh else 1)
            low, high = np.quantile(delta,[.025,.975])
            summary.append(dict(bank=b, condition=c, method=m, reference=r,
                                observed=original.mean(), expected=difference.mean(),
                                wins=np.count_nonzero(difference>1e-6), reps=len(delta),
                                mean=delta.mean(), lower=low, upper=high, positive=np.count_nonzero(delta>1e-6)))
    pd.DataFrame(summary).to_csv(HERE/f'vote_repeat_{b}.csv',index=False,float_format='%.8f')
    pd.DataFrame(per_budget).to_csv(HERE/f'vote_expected_{b}.csv',index=False,float_format='%.8f')
    print(b, 'verified', len(summary), len(per_budget))


if __name__ == '__main__':
    for bank in sys.argv[1:]:
        if bank == 'combine':
            for name in ('repeat','expected'):
                t = pd.concat([pd.read_csv(HERE/f'vote_{name}_{b}.csv') for b in BANKS], ignore_index=True)
                assert t.reps.eq(np.where(t.condition.str.startswith(('sym','asym')),REPS,1)).all()
                t.to_csv(HERE/f'vote_{name}.csv',index=False,float_format='%.8f')
        else:
            run(bank)
