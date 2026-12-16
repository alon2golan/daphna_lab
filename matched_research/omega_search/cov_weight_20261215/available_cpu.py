"""Same 300-epoch CPU MLP, training split, annotation and seeds as the disagreement screen."""
import sys
import numpy as np
import pandas as pd
from available_start import HERE, BANKS, ARMS, BASE, pilot, inputs
from noise_cpu import cases, STEPS
from peer_diversity import KEY, PAIR, sha

ADD=['available',*ARMS,'published']


def order(b,m,c,e,v):
    if m=='native_pc':
        from direction_interval import original
        assert b=='imagenet50'
        return original(b,c,'probcover',e)
    if m=='published':
        path=HERE.parent/f'transfer_uncertainty_20261212/released/{b}/evaluation/orders/{c}/paired_margin.npz'
        a=np.load(path)
        ids=a['local']
        assert len(ids)==len(np.unique(ids))==1400
        np.testing.assert_array_equal(a['rows'],e[ids])
        np.testing.assert_array_equal(a['known'],v[ids])
        return ids
    prefix='available_mix' if m in ARMS else 'available'
    ids=np.load(HERE/f'{prefix}_{b}.npz')[c+'_'+m]
    lock=pd.read_csv(HERE/f'{prefix}_lock.csv').set_index(['bank','condition','method'])
    assert lock.loc[b,c,m].order_digest==sha(ids)
    return ids


def fit(b,methods):
    import local_check
    local_check.torch.set_num_threads(1)
    assert b in BANKS and set(methods)<=set(ADD+['native_pc'])
    def select(bank,c,name,n,e,v):
        return order(bank,name.removeprefix('avail_'),c,e,v)[:n]
    local_check.run(b,cases(b),['avail_'+m for m in methods],STEPS,external=select)


if __name__=='__main__':fit(sys.argv[1],sys.argv[2:] or ADD)
