"""The identical 300-epoch CPU head and the two stronger PC checks for synthetic labels."""
import sys

import numpy as np
import pandas as pd

from revisit import BANKS, HERE, cases, history, shortlist, sha
from noise_cpu import STEPS
from transfer_cpu_report import PAIR
from noise_report import KEY
from direction_interval import original

RADII = {'byol':650, 'imagenet50':850}


def arm(b,c,name,eligible):
    if name=='previous_pc':
        if b=='byol':
            return original(b,'clean','probcover',eligible)[:2000]
        return np.load(HERE/f'scale_{b}.npz')['plain_850']
    assert name==shortlist()
    ids = history(b,c,name)
    t = pd.read_csv(HERE/'revisit_pilot_lock.csv').set_index(['bank','condition','method'])
    assert sha(ids)==t.loc[b,c,name].order_digest
    return ids


def fit(b,m):
    import local_check
    local_check.torch.set_num_threads(1)
    if m=='previous_pc':
        assert b in RADII
    def select(bank,c,name,n,eligible,y):
        return arm(b,c,m,eligible)[:n]
    local_check.run(b,cases(b),['revisit_'+m],STEPS,external=select)


def report():
    winner = shortlist()
    t = pd.read_csv(HERE/'revisit_trials.csv')
    scores = []
    for b in BANKS:
        for m in [winner]+(['previous_pc'] if b in RADII else []):
            for c in cases(b):
                raw = pd.read_csv(HERE/b/f'human_cpu/{c}_revisit_{m}.csv')
                assert raw.bank.eq(b).all() and raw.condition.eq(c).all() and sorted(raw.budget)==STEPS
                scores.append(raw.assign(method=m))
    head = pd.concat(scores,ignore_index=True)
    new = head.merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(new)==len(head)==39
    ref = pd.concat([pd.read_csv(HERE/f'{name}_mlp.csv') for name in ('noise','represented')])
    ref = ref[ref.bank.isin(BANKS)&~ref.method.eq('smooth')]
    assert len(ref)==144
    # Verify every archived matched trajectory, including its annotation digest.
    old = ref[~ref.method.isin(['uherding','maxherding'])]
    checked = old.merge(t,on=PAIR,validate='one_to_one')
    assert len(old)==len(checked)==96
    np.testing.assert_allclose(checked.one_nn_x, checked.one_nn_y, atol=1e-6)
    joined = pd.concat([ref,new],ignore_index=True)
    assert len(joined)==183 and not joined.duplicated(KEY+['method']).any()
    assert joined.seed.eq(0).all() and joined.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    assert joined.cpu_mlp.between(0,100).all() and joined.groupby(KEY).size().isin([7,8]).all()
    joined.to_csv(HERE/'revisit_mlp.csv',index=False,float_format='%.7f')
    for metric in ('one_nn','cpu_mlp'):
        d = joined.pivot(index=KEY, columns='method', values=metric)
        d['strong'] = d[['maxherding','uherding','fine_pc','previous_pc']].max(axis=1)
        out = d[['strong','fine_pc','disagreement','missing_class','two_limit']].rsub(d[winner],axis=0)
        print(metric, out.groupby(level=[0,1]).mean().round(2), sep='\n')


if __name__=='__main__':
    for item in sys.argv[1:]:
        if item=='report':
            report()
        else:
            b=item.removeprefix('pc_')
            assert b in BANKS
            fit(b,'previous_pc' if b!=item else shortlist())
