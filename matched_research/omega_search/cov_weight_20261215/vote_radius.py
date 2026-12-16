"""Recover the archived BYOL 0.65 curve using the exact same CPU head as 0.60."""
import sys

import numpy as np
import pandas as pd

from direction_interval import original, ref_frame
from evidence import HERE, cases, inputs, pilot
from transfer_cpu_report import PAIR
from noise_report import KEY

BANK = 'byol'


def source():
    x, test, truth, eligible, y, _, _, _, _, ann = inputs(BANK)
    ids = original(BANK, 'clean', 'probcover', eligible)[:2000]
    assert len(np.unique(ids)) == len(ids) == 2000
    ref = ref_frame(BANK).query('method=="probcover"').assign(bank=BANK)
    assert len(ref) == 200 and ref.seed.eq(0).all()
    for row in ref.itertuples():
        idx = ids[:row.budget]
        assert row.annotation_sha256 == ann[row.condition][1]
        assert row.membership_key == pilot.membership(eligible[idx], y[row.condition][idx])
    return ids, ref


def fit(shard, total):
    import local_check
    local_check.torch.set_num_threads(1)
    ids, _ = source()
    def select(b, c, name, n, eligible, y):
        return ids[:n]
    assert 0 <= shard < total
    local_check.run(BANK, cases(BANK), [f'vote_pc65_{shard}'],
                    list(range(100,1401,100))[shard::total], external=select)


def report():
    _, t = source()
    row = pd.concat([pd.read_csv(p) for p in (HERE/BANK/'human_cpu').glob('*_vote_pc65_*.csv')])
    new = row.assign(method='probcover')
    joined = t[PAIR+['one_nn']].merge(new[PAIR+['cpu_mlp']], on=PAIR, how='left', validate='one_to_one')
    mask = joined.condition.isin(cases(BANK)) & joined.budget.le(1400)
    assert len(new) == 28 and joined.cpu_mlp.notna().eq(mask).all()
    observations = pd.read_csv(HERE/'fixed_noise_byol.csv').query('method=="probcover"')
    check = joined.merge(observations, on=KEY, validate='one_to_one')
    assert len(check) == 200
    np.testing.assert_allclose(check.observed, check.one_nn, atol=1e-6)
    joined.to_csv(HERE/'vote_pc65.csv', index=False, float_format='%.7f')
    print('Verified BYOL radius 0.65', len(joined), len(new))


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    else:
        fit(*map(int, sys.argv[1:]))
