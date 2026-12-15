"""Direct, paired comparison of candidate eligibility and vote discount."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LEAD = 'pc_closer_every_vote'
OTHERS = ['pc_every_vote', 'pc_every_decay', 'pc_closer_every_decay']


def report(d):
    ids = ['bank', 'condition', 'draw', 'budget']
    subset = d[d.method.isin([LEAD, *OTHERS]) & d.condition.str.startswith('sym')]
    assert subset.groupby(ids).annotation_sha256.nunique().eq(1).all()
    assert subset.seed.eq(0).all()
    score = subset.pivot(index=ids, columns='method', values='one_nn')
    assert len(score) == 3*4*2*14 and score.notna().all().all()
    assert score.xs(100,level='budget').nunique(axis=1).eq(1).all()
    assert subset[subset.budget.eq(100)].groupby(ids).membership_key.nunique().eq(1).all()
    paired = score[OTHERS].rsub(score[LEAD], axis=0)
    avg = paired.groupby(level=['bank','condition','budget']).mean().round(6)
    long = avg.reset_index().melt(id_vars=['bank','condition','budget'], var_name='reference', value_name='pp')
    out = long.assign(win=long.pp.gt(0),tie=long.pp.eq(0)).groupby(['bank','reference']).agg(
        wins=('win','sum'),ties=('tie','sum'),mean_pp=('pp','mean')).reset_index()
    return out


if __name__ == '__main__':
    table = report(pd.concat([pd.read_csv(HERE/(k+'_scores.csv')) for k in ('closer','confirmation','discount')]))
    print(table.round(3).to_string(index=False))
    print(table.groupby('reference').agg({'wins':'sum','ties':'sum','mean_pp':'mean'}))
    table.to_csv(HERE/'component.csv',index=False,float_format='%.6f')
