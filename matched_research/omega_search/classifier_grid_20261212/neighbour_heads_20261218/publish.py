"""Validate CPU replays against the original A–D counts, then export the full paired panel."""
from pathlib import Path
import numpy as np
import pandas as pd

from roster import HERE, dashboard, classifier_sync, app

OLD = HERE.parent / 'ablations'
COUNTS = OLD / 'neighbour_interpolation_20261218/counts/test0'
KEYS = dict(local75='local75_l0.75_a1.25', blend30='blend13_g0.4_b30',
            class_cov='blend50_b30_both_r0.01')
CASES = ['clean','sym20','sym30','sym40','sym50','cifar100n']


def verify(frame):
    for bank, group in frame.groupby('bank'):
        pins = pd.read_csv(OLD/f'{bank}_pairs.csv')
        pins = pins[pins.selection.isin([0,10,11])]
        match = pins.merge(group, on=list(set(pins.columns) & set(group.columns)), validate='1:1')
        assert len(match) == len(pins) == (300 if bank == 'imagenet50' else 360)
        with np.load(COUNTS/f'{bank}.npz') as archive:
            for metric, name in KEYS.items():
                part = match
                cases = CASES
                if metric == 'class_cov':
                    cases = ['clean','cifar100n']
                    part = part[part.condition.isin(cases)]
                orig = archive[name][part.selection,part.condition.map(cases.index),part.budget//100-1]
                delta = np.abs(part[metric].to_numpy() - orig)
                print(bank, metric, 'overlap', len(part), 'different', np.count_nonzero(delta),
                      'max test count difference', delta.max())
                assert delta.max() <= 2


def publish():
    paths = sorted((HERE/'results').glob('*.csv'))
    assert len(paths)==29, len(paths)
    raw = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    roster = dashboard()
    assert len(raw) == len(roster) == 5183
    assert set(raw) == set(roster) | set(KEYS)
    complete = roster.merge(raw, on=classifier_sync.PAIRS, validate='1:1')
    assert len(complete)==len(roster)
    verify(complete)
    tmp = app.CANDIDATES.with_suffix('.pending.gz')
    complete.to_csv(tmp, index=False, compression={'method':'gzip','mtime':0})
    scores = app.add_candidates(roster, tmp)
    assert scores[list(KEYS)].notna().all().all()
    print(scores.groupby(['bank','method'])[list(KEYS)].count())
    print('100–2,000 label histories', sum(scores.budget<=2000))
    tmp.replace(app.CANDIDATES)


if __name__ == '__main__':
    publish()
