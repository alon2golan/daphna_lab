"""Score only complete predeclared three-budget, four-policy interpolation cells."""
import argparse
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
POOLS=(20261207,20261208)
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')
REFS=('maxherding','uherding','bootstrap')
ARM='uncovered_support'
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def score(data,partial=False):
    names=['pool_seed','condition','method','budget']
    expected=pd.MultiIndex.from_product([POOLS,CASES,(ARM,*REFS),(500,600,700)],names=names)
    present=data.set_index(names).index
    if (present.has_duplicates or len(present.difference(expected)) or (not partial and len(present)!=240)
            or not data.seed.eq(0).all() or data.groupby(['pool_seed','condition']).annotation_sha256.nunique().ne(1).any()
            or not data.query('condition=="cifar100n"').annotation_sha256.eq(HUMAN).all() or data[['training_key','membership_key','one_nn','mlp']].isna().any().any()):
        raise ValueError('Unexpected native fold, budget, annotation or missing fit')
    for c,g in data.groupby('condition'):
        if g.annotation_sha256.nunique()!=(1 if c in ('clean','cifar100n') else g.pool_seed.nunique()):
            raise ValueError('Mismatched held-out draws')
    result=[]
    for metric in ('mlp','one_nn'):
        wide=data.pivot(index=['pool_seed','condition','budget'],columns='method',values=metric).reindex(columns=[ARM,*REFS]).dropna()
        blocks={}
        for (seed,c),g in wide.groupby(level=['pool_seed','condition']):
            if len(g)==3:
                blocks[(seed,c)]=g
        for seed,g in wide.groupby(level='pool_seed'):
            conditions=g.index.get_level_values('condition')
            for domain,b,n in [('all_ten',g,30),('all_symmetric',g[conditions.str.startswith('sym')],12),('all_asymmetric',g[conditions.str.startswith('asym')],12)]:
                if len(b)==n:
                    blocks[(seed,domain)]=b
        for domain in (*CASES,'all_ten','all_symmetric','all_asymmetric'):
            if all((seed,domain) in blocks for seed in POOLS):
                blocks[('pooled',domain)]=pd.concat([blocks[(seed,domain)] for seed in POOLS])
        for (seed,domain),g in blocks.items():
            deltas=g[list(REFS)].rsub(g[ARM],axis=0).round(4)
            joint=int(deltas.gt(0).all(axis=1).sum())
            for ref in REFS:
                z=deltas[ref]
                result.append(dict(scope='pooled' if seed=='pooled' else 'one_pool',pool_seed=None if seed=='pooled' else seed,
                    condition=domain,method=ARM,reference=ref,metric=metric,n=len(g),mean_pp=z.mean(),wins=int(z.gt(0).sum()),ties=int(z.eq(0).sum()),
                    joint_wins=joint,condition_pass=(z.mean()>=.50-1e-10 and z.gt(0).sum()>=2) if seed!='pooled' and domain in CASES else None))
    return pd.DataFrame(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args();result=score(pd.read_csv(HERE/'accuracy.csv'),a.partial)
    if not result.empty:
        result['pool_seed']=result.pool_seed.astype('Int64')
        result.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
        tests=result[result.condition.isin(CASES)&result.scope.eq('one_pool')]
        cross=[]
        for (metric,c,ref),g in tests.groupby(['metric','condition','reference']):
            if len(g)==2:
                cross.append(dict(metric=metric,condition=c,reference=ref,passes_both_pools=bool(g.condition_pass.all()),
                                  mean_pp=g.mean_pp.mean(),wins=int(g.wins.sum()),ties=int(g.ties.sum()),n=6,joint_wins=int(g.joint_wins.sum())))
        if cross:
            pd.DataFrame(cross).to_csv(HERE/'cross_pool.csv',index=False,float_format='%.5f')
