"""Combine verified fresh checkpoints with a single copy of the fixed human control."""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OMEGA = HERE.parents[1]
DRAWS = ('20261231', '20270101')
METHODS = ('maxherding', 'uherding', 'bootstrap', 'js', 'margin_bootstrap')
COLUMNS = ['condition','method','budget','seed','mlp','one_nn','membership_key','annotation_sha256','noise_draw','reused']
BUDGETS = range(100, 2001, 100)
HUMAN_HASH = 'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def collect(directory):
    fixed = pd.concat([pd.read_csv(OMEGA/'results/accuracy.csv'), pd.read_csv(HERE.parent/'margin_accuracy.csv')])
    human = fixed[fixed.condition.eq('cifar100n') & fixed.method.isin(METHODS)].copy()
    if set(human.annotation_sha256) != {HUMAN_HASH}:
        raise ValueError('Fixed human label vector changed')
    frames = [human.assign(noise_draw='fixed-human', reused=True)]
    for draw in DRAWS:
        d = pd.read_csv(directory/f'{draw}.csv')
        if set(d.condition) != {'asym40'} or set(d.method) != set(METHODS):
            raise ValueError('Incorrect fresh-noise comparison')
        frames.append(d.assign(noise_draw=draw, reused=False))
    expected = pd.MultiIndex.from_product([METHODS,BUDGETS], names=['method','budget'])
    for d in frames:
        index = d.set_index(expected.names).index
        if not index.is_unique or not index.sort_values().equals(expected.sort_values()):
            raise ValueError('Incomplete native validation grid')
        if (not d.seed.eq(0).all() or d.annotation_sha256.nunique()!=1 or d.membership_key.isna().any()
                or not d[['one_nn','mlp']].apply(lambda x:x.between(0,100).all()).all()):
            raise ValueError('Unmatched trainer, noise draw, or native test metric')
        first = d[d.budget.eq(100)]
        if first[['membership_key','one_nn']].nunique().ne(1).any():
            raise ValueError('Unmatched first acquired group')
        if d.reused.all():
            # Preserve the original independent near-identical human warm-start fits.
            mlp = first.set_index('method').mlp
            expected_human = {m:31.42 if m=='margin_bootstrap' else 31.41 for m in METHODS}
            if any(abs(mlp[m] - expected_human[m]) > 1e-8 for m in METHODS):
                raise ValueError('Fixed human warm-start results changed')
        elif first.mlp.nunique() != 1:
            raise ValueError('Fresh-noise arms did not share their initial fit')
    if len({d.annotation_sha256.iat[0] for d in frames})!=3:
        raise ValueError('Repeated annotation vector')
    data=pd.concat(frames)[COLUMNS].sort_values(['noise_draw','condition','method','budget'])
    data.to_csv(HERE/'accuracy.csv',index=False)
    summary=[]
    for draw, g in data[data.budget.ge(400)].groupby('noise_draw'):
        for metric in ('mlp','one_nn'):
            m=g.pivot(index='budget',columns='method',values=metric)
            for ref in METHODS[:-1]:
                delta=(m.margin_bootstrap-m[ref]).round(4)
                summary.append(dict(noise_draw=draw,metric=metric,reference=ref,mean_pp=delta.mean(),
                                    wins=delta.gt(0).sum(),ties=delta.eq(0).sum(),n=len(delta)))
    pd.DataFrame(summary).to_csv(HERE/'summary.csv',index=False,float_format='%.5f')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    collect(p.parse_args().directory)
