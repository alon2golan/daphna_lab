"""All 14 fits are needed because the online weight changes the first batch."""
import sys

import numpy as np
import pandas as pd
from evidence import BANKS, HERE, cases, sha
from transfer_cpu_report import PAIR
from noise_report import KEY
from class_report import stats
from vote_report import add_radius


def fit(b, shard, total):
    import local_check
    local_check.torch.set_num_threads(1)
    ids = np.load(HERE/f'vote_online_{b}.npz')['ids']
    pins = pd.read_csv(HERE/'vote_online_lock.csv').set_index('bank')
    assert pins.loc[b].order_digest == sha(ids) and 0 <= shard < total
    def select(bank, condition, method, n, eligible, y):
        return ids[:n]
    local_check.run(b, cases(b), [f'vote_nowavg_{shard}'],
                    list(range(100,1401,100))[shard::total], external=select)


def report():
    t = pd.read_csv(HERE/'vote_online.csv')
    obs = pd.concat([pd.read_csv(p) for b in BANKS for p in
                     (HERE/b/'human_cpu').glob('*_vote_nowavg_*.csv')], ignore_index=True)
    obs['method'] = 'instantf'
    fit = t[PAIR+['one_nn']].merge(obs[PAIR+['cpu_mlp']], on=PAIR, validate='one_to_one')
    assert len(fit) == len(obs) == 70 and fit.groupby(KEY[:2]).size().eq(14).all()
    fit.to_csv(HERE/'vote_online_mlp.csv', index=False, float_format='%.7f')
    base = pd.read_csv(HERE/'evidence_blend_mlp.csv')
    z = pd.concat([fit,base]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    z['originals'] = z[['maxherding','uherding','fine_pc','pc']].max(axis=1,skipna=False)
    z = add_radius(z,'cpu_mlp')
    a = pd.DataFrame(stats(z, 'MLP', ['instantf'], ['now3','scalar','times','maxherding','uherding',
                                              'fine_pc','pc65','originals'], [1400]))
    a.to_csv(HERE/'vote_online_mlp_summary.csv',index=False,float_format='%.7f')
    print(a.query('reference in ["originals","now3"]')[['bank','condition','reference','wins','mean_pp']].round(3))


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    else:
        fit(sys.argv[1], *map(int,sys.argv[2:]))
