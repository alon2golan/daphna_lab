"""Summarize candidate versus established and matched count-only controls per fresh pool."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
METHODS=('posterior_variance','posterior_reduction')
SEEDS=(20270106,20270109)
CONDITIONS=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')


def score():
    output=[]
    for seed in SEEDS:
        raw=pd.read_csv(HERE/f'accuracy_{seed}.csv')
        arms=['maxherding','bootstrap',*METHODS,'count_variance','count_reduction']
        ix=['method','condition','budget']
        expected=pd.MultiIndex.from_product([arms,CONDITIONS,range(100,2001,100)],names=ix)
        if not raw.set_index(ix).index.sort_values().equals(expected.sort_values()):
            raise ValueError('Incomplete or duplicate pilot records')
        if not raw.seed.eq(seed).all() or raw.pool_sha256.nunique()!=1 or raw.query('budget==100').acquired_order_sha256.nunique()!=1:
            raise ValueError('Unmatched pool or warm start')
        wide=raw.query('budget >= 400').pivot(index=['condition','budget'],columns='method',values='one_nn')
        name=wide.index.get_level_values('condition')
        domain={d:wide[name==d] for d in CONDITIONS}
        domain.update(all_symmetric=wide[name.str.startswith('sym')],all_asymmetric=wide[name.str.startswith('asym')],overall=wide)
        for candidate in METHODS:
            for reference in ('maxherding','bootstrap',candidate.replace('posterior','count')):
                for d,part in domain.items():
                    delta=(part[candidate]-part[reference]).round(4)
                    output.append(dict(seed=seed,method=candidate,domain=d,reference=reference,mean_pp=delta.mean(),
                                       wins=int(delta.gt(0).sum()),ties=int(delta.eq(0).sum()),budgets=len(delta)))
    result=pd.DataFrame(output)
    result.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
    return result


if __name__=='__main__':
    df=score()
    print(df.query('domain in ["clean","cifar100n","overall","all_symmetric","all_asymmetric"]').to_string(index=False))
