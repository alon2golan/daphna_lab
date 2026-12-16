"""Partial source normalization with both graph and visual overlap."""
import sys

import numpy as np
import pandas as pd
from angular import BANKS, cases
from class_report import KEY, stats
from transfer_cpu_report import PAIR
from vote_report import add_radius

from angular import centered
from mass_shrink import multiplier
from mass_balance import product, immediate
from view_average import (ALL, HERE, TwoViews, ViewScreen, cover, inputs, make_kernel, parent,
                          past, lock, report)

ARMS = ['instantf', 'graph_scale', 'both_scale']


def generate(bank):
    x, _, _, _, y, frozen, _, near, z, _ = inputs(bank)
    assert bank in ALL and (bank == 'imagenet50' or 'cifar100n' in y)
    k = make_kernel(bank, x, frozen, near, z)
    ref = parent(bank)['instantf']
    np.testing.assert_array_equal(ref, np.load(HERE/f'view_average_{bank}.npz')['instantf'])
    z = np.ascontiguousarray(z, dtype=float)
    n, c = z.shape
    volume = product(z, np.ones(n))*(c/n)
    h = multiplier(volume, 'dimension')
    np.testing.assert_array_equal(immediate(k, z, source_scale=h), past(bank, 'dimension'))
    paths = {'instantf': ref}
    f = centered(x)
    for m in ARMS[1:]:
        counter = TwoViews(z, f, 'instantf', graph_scale=h, feature_scale=h if m=='both_scale' else None)
        ids = cover(k, z, m, count=counter)
        paths[m] = ids
        print(bank, m, len(np.setdiff1d(ids[:1400], ref[:1400])), flush=True)
    np.savez_compressed(HERE/f'view_volume_{bank}.npz', **paths)


def history(bank, method):
    if method not in ARMS:
        return past(bank, method)
    return np.load(HERE/f'view_volume_{bank}.npz')[method]


screen = ViewScreen('view_volume', ARMS, history)



def exploratory_fit(bank, shard, total):
    import local_check
    local_check.torch.set_num_threads(1)
    assert screen.choice() == 'graph_scale' and bank in BANKS and 0 <= shard < total
    a = history(bank, 'both_scale')
    local_check.run(bank, cases(bank), [f'view_volume_both_scale_{shard}'],
                    list(range(100,1401,100))[shard::total], external=lambda b,c,m,n,e,v:a[:n])


def neural():
    t = pd.read_csv(HERE/'view_volume_trials.csv')
    combined = []
    for method in ARMS[1:]:
        fits = pd.concat([pd.read_csv(p) for b in BANKS for p in sorted(
            (HERE/b/'human_cpu').glob(f'*_view_volume_{method}_*.csv'))], ignore_index=True)
        fits['method'] = method
        matched = fits.merge(t[PAIR+['one_nn']], on=PAIR, validate='one_to_one')
        assert len(matched) == len(fits) == 70 and matched.cpu_mlp.between(0,100).all()
        combined.append(matched)
    net = pd.concat(combined, ignore_index=True)
    bulk = pd.read_csv(HERE/'consensus_readouts.csv')
    base = pd.read_csv(HERE/'vote_online_mlp.csv')
    dim = pd.read_csv(HERE/'mass_shrink_mlp.csv')
    for arm in [base,dim]:
        assert len(arm) == 70
        if arm is base:
            assert len(arm.merge(t, on=PAIR, validate='one_to_one')) == 70
    check = bulk.merge(base, on=PAIR, validate='one_to_one')
    assert len(check) == len(base) == 70 and not bulk.method.eq('dimension').any()
    np.testing.assert_allclose(check.cpu_mlp_x, check.cpu_mlp_y, atol=1.e-6)
    full = pd.concat([bulk, dim, net])
    assert full.groupby(KEY).annotation_sha256.nunique().eq(1).all() and full.seed.eq(0).all()
    q = full.pivot(index=KEY, columns='method', values='cpu_mlp').reset_index()
    refs = ['maxherding','uherding','fine_pc','published','pc']
    assert len(q)==70 and q[refs+ARMS+['dimension','now3']].notna().all().all()
    q['originals'] = q[refs].max(axis=1)
    q = add_radius(q, 'cpu_mlp')
    summary = pd.DataFrame(stats(q, 'MLP', ARMS[1:],
                           ['instantf','dimension','now3','originals',*refs], [1400]))
    net.to_csv(HERE/'view_volume_mlp.csv', index=False, float_format='%.7f')
    summary.to_csv(HERE/'view_volume_mlp_summary.csv', index=False, float_format='%.7f')
    print(summary[summary.reference.isin(['instantf','dimension','originals'])].pivot(
        index=['condition','bank','method'], columns='reference', values=['wins','mean_pp']).round(3).to_string())


if __name__ == '__main__':
    task = sys.argv[1]
    if task in ('lock','valid','test'):
        lock(screen.stem, ARMS)
        if task != 'lock':
            screen.run(task == 'valid')
        if task == 'test':
            report(screen)
    elif task == 'fit':
        screen.fit(sys.argv[2], *map(int, sys.argv[3:]))
    elif task == 'second':
        exploratory_fit(sys.argv[2], *map(int, sys.argv[3:]))
    elif task == 'mlp':
        neural()
    else:
        generate(task)
