"""Replay the exact candidate grid listed in the original score file. Resume completed orders."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from pilot import HERE,run


def replay(bank, native=False):
    data=pd.read_csv(HERE/'accuracy.csv')
    panel=data[(data.bank==bank)&(data.budget==100)]
    for prefix,control in [('pc_','unit'),('mh_','mh_unit')]:
        keys=panel[panel.method.str.startswith(prefix)]
        cases=keys.condition.unique().tolist()
        run(bank,[control],cases)
        for conditions in keys.groupby('method').condition.apply(lambda c:tuple(sorted(c))).unique():
            methods=sorted(m for m,f in keys.groupby('method') if tuple(sorted(f.condition))==conditions)
            run(bank,methods,list(conditions))
    with np.load(HERE/'selected_indices.npz') as verified:
        for r in panel.itertuples():
            key=f'{bank}/orders/{r.condition}/{r.method}'
            with np.load(HERE/f'{key}.npz') as data:
                np.testing.assert_array_equal(verified[key],data['local'])
    print('Verified',len(panel),'trajectories for',bank,flush=True)
    if native:
        from local_check import run as local
        pairs=pd.read_csv(HERE/'cpu_pairs.csv')
        checks=pairs[pairs.bank==bank]
        local(bank,checks.condition.unique().tolist(),checks.method.unique(),sorted(checks.budget.unique()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    for b in ('byol','simclr','imagenet50'):
        replay(b,args.cpu)
