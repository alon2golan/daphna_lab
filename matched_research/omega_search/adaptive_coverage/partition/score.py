"""Pair each audited classifier outcome with same-budget, same-annotation references."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
METHODS=('partition_population','partition_uniform')
REFERENCES=('maxherding','uherding','bootstrap','js')
CONDITIONS=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')


def compare(candidate, references):
    data=pd.concat([candidate, references[references.method.isin(REFERENCES)]],ignore_index=True)
    e=pd.MultiIndex.from_product([[*METHODS,*REFERENCES],CONDITIONS,range(100,2001,100)], names=['method','condition','budget'])
    a=data.set_index(e.names).index
    if (not a.is_unique or not a.sort_values().equals(e.sort_values()) or not data.seed.eq(0).all()
            or data.groupby('condition').annotation_sha256.nunique().ne(1).any()
            or data.query('budget==100').groupby('condition').membership_key.nunique().ne(1).any()
            or data[['mlp','one_nn','membership_key','annotation_sha256']].isna().any().any()):
        raise ValueError('Incomplete or unmatched reference/candidate grid')
    summary=[]
    for metric in ('mlp','one_nn'):
        table=data.query('budget>=400').pivot(index=['condition','budget'],columns='method',values=metric)
        conditions=table.index.get_level_values('condition')
        domains={'overall':table,'all_symmetric':table[conditions.str.startswith('sym')],
                 'all_asymmetric':table[conditions.str.startswith('asym')]}
        domains.update({c:table[conditions==c] for c in CONDITIONS})
        for domain,part in domains.items():
            for candidate in METHODS:
                for ref in REFERENCES:
                    delta=(part[candidate]-part[ref]).round(5)
                    summary.append(dict(method=candidate,metric=metric,domain=domain,reference=ref,n=len(delta),
                                        mean_pp=delta.mean(),wins=delta.gt(0).sum(),ties=delta.eq(0).sum()))
    return pd.DataFrame(summary)


if __name__=='__main__':
    result=compare(pd.read_csv(HERE/'accuracy.csv'),pd.read_csv(HERE.parents[1]/'results/accuracy.csv'))
    result.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
