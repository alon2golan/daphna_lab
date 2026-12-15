"""Strict paired reference comparisons. A tie is never a win. Do not pick weights per cell."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from vast_herding_dashboard_20261120 import covherding as cov


def tables():
    experiments = pd.read_csv(ROOT/'accuracy.csv')
    for b in ('byol','simclr','imagenet50'):
        radius = .85 if b=='imagenet50' else .65
        ref = cov.encoder_results(b,radius)
        pub = cov.released_scores(b)
        pub = pub.assign(method='published')
        part = experiments[experiments.bank==b]
        data = pd.concat([ref, pub, part], ignore_index=True)
        assert data.groupby('condition').annotation_sha256.nunique().eq(1).all() and data.seed.eq(0).all()
        for field in ['one_nn','mlp']:
            scores = data.pivot(index=['condition','budget'], columns='method',values=field)
            baseline = ['probcover','maxherding','uherding']
            scores['best3'] = scores[baseline].max(axis=1,skipna=False)
            scores['best4'] = scores[baseline+['npc']].max(axis=1,skipna=False)
            scores['best5'] = scores[baseline+['npc','published']].max(axis=1,skipna=False)
            for method in part.method.unique():
                for refname in [*baseline,'npc','published','best3','best4','best5']:
                    gain = (scores[method]-scores[refname]).dropna().round(6).rename('pp').reset_index()
                    if gain.empty:
                        continue
                    gain['regime'] = gain.condition.str.rstrip('0123456789')
                    yield gain.assign(bank=b, method=method, reference=refname, metric=field)


if __name__ == '__main__':
    pairs = pd.concat(tables(),ignore_index=True)
    pairs['win'] = pairs.pp>0
    pairs['tie'] = pairs.pp.eq(0)
    for cap in (1400,2000):
        s=pairs[pairs.budget<=cap].groupby(['bank','metric','method','regime','reference']).agg(
            pairs=('pp','size'),wins=('win','sum'),ties=('tie','sum'),mean_pp=('pp','mean')).reset_index()
        s.to_csv(ROOT/f'paired_{cap}.csv',index=False,float_format='%.5f')
        if cap==1400:
            d=s[(s.regime=='sym')&s.reference.isin(['best3','npc','probcover'])&(s.metric=='one_nn')]
            print(d.pivot(index=['method','bank'], columns='reference',values=['wins','mean_pp']).round(2))
