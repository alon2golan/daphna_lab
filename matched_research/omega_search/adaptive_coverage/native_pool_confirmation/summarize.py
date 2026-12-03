"""Pair full 40k native heads on exact rounds, noise and pool, keeping all test domains."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')
CANDIDATES=('uncovered_support','outer_bootstrap_support')
PRIMARY=('maxherding','uherding','bootstrap')
METHODS=(*PRIMARY,*CANDIDATES)
BUDGETS=(400,800,1200,1600,2000)
POOLS=(20261207,20261208)
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def summarize(data):
    ix=['pool_seed','condition','method','budget']
    expected=pd.MultiIndex.from_product([POOLS,CASES,METHODS,BUDGETS],names=ix)
    if (not data.set_index(ix).index.sort_values().equals(expected.sort_values()) or not data.seed.eq(0).all()
            or data.groupby(['pool_seed','condition']).annotation_sha256.nunique().ne(1).any()
            or set(data.query('condition=="cifar100n"').annotation_sha256)!={HUMAN}
            or data[['membership_key','training_key','mlp','one_nn']].isna().any().any()):
        raise ValueError('Incomplete classifier or invalid pool/annotation pairing')
    hashes=data.groupby('condition').annotation_sha256.nunique()
    if not hashes[['clean','cifar100n']].eq(1).all() or not hashes.drop(['clean','cifar100n']).eq(2).all():
        raise ValueError('Unexpected cross-pool annotation vectors')
    rows=[]
    for pool,g in data.groupby('pool_seed'):
        for metric in ('mlp','one_nn'):
            w=g.pivot(index=['condition','budget'],columns='method',values=metric)
            cv=w.index.get_level_values('condition')
            domains={c:w[cv==c] for c in CASES}
            domains.update(overall=w,all_asymmetric=w[cv.str.startswith('asym')],all_symmetric=w[cv.str.startswith('sym')])
            for domain,x in domains.items():
                for arm in CANDIDATES:
                    refs=(*PRIMARY,'uncovered_support') if arm=='outer_bootstrap_support' else PRIMARY
                    diff=x[list(refs)].rsub(x[arm],axis=0).round(4)
                    joint=int(diff[list(PRIMARY)].gt(0).all(axis=1).sum())
                    individual=bool((diff[list(PRIMARY)].mean().ge(.5)&diff[list(PRIMARY)].gt(0).sum().ge(4)).all()) if domain in CASES else None
                    for ref in refs:
                        delta=diff[ref]
                        rows.append(dict(pool_seed=pool,method=arm,domain=domain,metric=metric,reference=ref,n=len(x),
                                         mean_pp=delta.mean(),wins=int(delta.gt(0).sum()),ties=int(delta.eq(0).sum()),
                                         joint_wins=joint,individual_checks_pass=individual,
                                         condition_pass=(individual and joint>=4) if domain in CASES else None))
    return pd.DataFrame(rows)


if __name__=='__main__':
    result=summarize(pd.read_csv(HERE/'accuracy.csv'))
    result.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
    gates=result[result.domain.isin(CASES)&result.metric.eq('mlp')&result.reference.eq('maxherding')]
    print(gates.pivot(index=['method','domain'],columns='pool_seed',values='condition_pass').to_string())
