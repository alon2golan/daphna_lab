"""Match each control to the frozen candidate. Never infer missing reference scores."""
from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
METHODS = ('released_uherding', 'uherding')
LEAD = 'pc_closer_every_vote'
KEY = ['bank', 'condition', 'draw', 'budget']
BUDGETS = list(range(100, 1401, 100))


def read_scores(root=HERE):
    jobs = json.loads((root/'tasks.json').read_text())
    assert len(jobs) == 62
    scores = []
    for i, task in enumerate(jobs):
        for method in METHODS:
            path = root/'scores'/f'{i:02d}_{method}.csv'
            if not path.exists():
                continue
            t = pd.read_csv(path, dtype={'draw':str})
            for k, value in {**task, 'method':method, 'seed':0}.items():
                if not t[k].eq(value).all():
                    raise ValueError(f'{path} does not match {k}')
            if (t.budget.tolist() != BUDGETS or not t.one_nn.between(0,100).all()
                or not t.membership_key.str.fullmatch('[0-9a-f]{64}').fillna(False).all()):
                raise ValueError(f'Invalid score panel {path}')
            scores.append(t)
    if not scores:
        return pd.DataFrame()
    return pd.concat(scores,ignore_index=True)


def join(d, controls):
    parent = d[d.condition.str.startswith('sym') | d.condition.eq('cifar100n')]
    parent = parent[parent.budget.isin(BUDGETS)]
    panel = pd.concat([parent,controls], ignore_index=True)
    if panel.duplicated(KEY+['method']).any() or not panel.groupby(KEY).annotation_sha256.nunique().eq(1).all():
        raise ValueError('Duplicate measurements or changed noise vectors')
    t = panel.pivot(index=KEY, columns='method', values='one_nn').reindex(
        columns=[LEAD, 'probcover','maxherding', *METHODS])
    if not t[[LEAD,'probcover','maxherding']].notna().all().all():
        raise ValueError('Unmatched reference')
    t = t.dropna()
    # Exactly five draws per synthetic condition, one fixed human vector.
    expected = t.index.get_level_values('condition').map(lambda c: 1 if c == 'cifar100n' else 5)
    complete = t.groupby(level=['bank','condition'])[LEAD].transform('size').eq(expected*len(BUDGETS))
    t = t[complete]
    if t.empty:
        return pd.DataFrame()
    score = t.pop(LEAD)
    t['with_published'] = t.max(axis=1, skipna=False)
    paired = t.rsub(score,axis=0).groupby(level=['bank','condition','budget']).mean().round(6)
    g = paired.reset_index().melt(id_vars=['bank','condition','budget'],var_name='reference',value_name='gain')
    return g.assign(win=g.gain.gt(0), tie=g.gain.eq(0)).groupby(['bank','condition','reference']).agg(
        wins=('win','sum'),ties=('tie','sum'),mean_pp=('gain','mean')).reset_index()


def write(frame, name):
    path = OUT/name
    tmp = path.with_suffix('.pending')
    frame.to_csv(tmp,index=False,float_format='%.6f')
    tmp.replace(path)


if __name__ == '__main__':
    controls = read_scores()
    print('Complete acquisitions',len(controls)//14,'of 124')
    if not controls.empty:
        data = pd.read_csv(OUT/'locked_scores.csv',dtype={'draw':str})
        table = join(data,controls)
        write(controls,'locked_u_scores.csv')
        if not table.empty:
            print(table[table.reference.eq('with_published')].to_string(index=False))
            write(table,'locked_u.csv')
