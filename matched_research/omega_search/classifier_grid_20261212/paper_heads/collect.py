"""Publish only the complete matched grid. A row is one selection at one budget."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
UI = HERE.parents[3] / 'vast_herding_dashboard_20261120'
BANKS = ('byol','simclr','imagenet50')
METHODS = ('maxherding','probcover','uherding','npc')
REFS = ['simpleshot','protonet','cnaps','global','cosine']
KEY = ['bank','method','condition','budget','membership_key']


def collect():
    result = []
    for bank in BANKS:
        parts = []
        for method in METHODS:
            part = pd.read_csv(HERE/f'{bank}_{method}.csv')
            assert part.bank.eq(bank).all() and part.method.eq(method).all()
            parts.append(part)
        base = pd.concat(parts, ignore_index=True)
        check = pd.read_csv(HERE/f'{bank}_control.csv')
        merged = base.merge(check, on=KEY, how='outer', validate='1:1', indicator=True)
        assert merged['_merge'].eq('both').all()
        assert merged.replay_difference.eq(0).all()
        result.append(merged.drop(columns=['_merge','replay_difference']))
    data = pd.concat(result, ignore_index=True)
    assert len(data)==2315 and not data.duplicated(KEY[:-1]).any()
    assert data.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert data[['local', *REFS]].apply(lambda s:s.between(0,100)).all().all()
    return data.sort_values(KEY)


def stats(data):
    rows = []
    for bank, g in [('all', data), *data.groupby('bank')]:
        for regime, h in [('all', g), ('clean', g[g.condition=='clean']),
                          ('symmetric', g[g.condition.str.startswith('sym')]),
                          ('asymmetric', g[g.condition.str.startswith('asym')]),
                          ('human', g[g.condition=='cifar100n'])]:
            if h.empty:
                continue
            for ref in [*REFS, 'best_of_three']:
                refscore = h[REFS[:3]].max(axis=1) if ref=='best_of_three' else h[ref]
                gain = (h.local - refscore).round(6)
                rows.append(dict(bank=bank, regime=regime, reference=ref, pairs=len(h),
                                 local_mean=h.local.mean(), ref_mean=refscore.mean(), gain_pp=gain.mean(),
                                 wins=(gain>0).sum(), ties=(gain==0).sum(), losses=(gain<0).sum()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    data = collect()
    data.to_csv(UI/'paper_classifiers.csv', index=False, float_format='%.6f')
    results = stats(data)
    results.to_csv(HERE/'summary.csv', index=False, float_format='%.6f')
    print(results.query("regime=='all' or bank=='all' and reference=='best_of_three'").round(2).to_string(index=False))
