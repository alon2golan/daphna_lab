"""Match each 40k herding candidate to the released PC order on the identical condition and budget."""
import argparse
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CASES=('cifar100n','clean','sym50','asym40')
POOLS=(20261207,20261208)
ARMS=('uncovered_support','outer_bootstrap_support','inner_bootstrap_support')
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'
KEY=['pool_seed','condition','budget']


def metric_pairs(metric,partial=False):
    if metric=='one_nn':
        source=BASE.parent/'uncertain_pool_confirmation/one_nn.csv'
        arms=pd.read_csv(source)
        pc=pd.read_csv(HERE/'one_nn.csv')
        budgets=range(100,2001,100)
    else:
        arms=pd.concat([pd.read_csv(BASE/'accuracy.csv'),pd.read_csv(BASE/'inner/accuracy.csv')],ignore_index=True)
        pc=pd.read_csv(HERE/'accuracy.csv')
        if not pc.seed.eq(0).all() or not arms.seed.eq(0).all() or pc.training_key.isna().any():
            raise ValueError('Changed native MLP head or verification key')
        budgets=[400,800,1200,1600,2000]
    ix=KEY+['method']
    data=pd.concat([arms[arms.method.isin(ARMS)&arms.condition.isin(CASES)],pc],ignore_index=True)
    expected=pd.MultiIndex.from_product([POOLS,CASES,budgets,(*ARMS,'probcover')],names=ix)
    present=data.set_index(ix).index
    if (present.has_duplicates or len(present.difference(expected)) or (not partial and len(present)!=len(expected))
            or data.groupby(['pool_seed','condition']).annotation_sha256.nunique().ne(1).any()
            or not data.query('condition=="cifar100n"').annotation_sha256.eq(HUMAN).all()
            or data[['membership_key',metric]].isna().any().any()):
        raise ValueError(f'Unmatched held-out {metric} comparison')
    key=KEY+['annotation_sha256']
    candidate=data[data.method.isin(ARMS)][key+['method',metric]].rename(columns={metric:'candidate_accuracy'})
    ref=data[data.method.eq('probcover')][key+[metric]].rename(columns={metric:'reference_accuracy'})
    pairs=candidate.merge(ref,on=key,validate='many_to_one')
    pairs['reference']='probcover'
    pairs['metric']=metric
    pairs['difference_pp']=(pairs.candidate_accuracy-pairs.reference_accuracy).round(4)
    return pairs


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    kinds=[m for m,f in [('one_nn','one_nn.csv'),('mlp','accuracy.csv')] if (HERE/f).exists()]
    if not args.partial and len(kinds)!=2:
        raise ValueError('Missing complete native or 1NN reference grid')
    paired=pd.concat([metric_pairs(m,args.partial) for m in kinds],ignore_index=True)
    paired.to_csv(HERE/'paired.csv',index=False,float_format='%.5f')
    result=[]
    for (seed,c,arm,m),g in paired[paired.budget>=400].groupby(['pool_seed','condition','method','metric']):
        n=len(g)
        if n!=(5 if m=='mlp' else 17):
            continue
        diff=g.difference_pp
        result.append(dict(pool_seed=seed,condition=c,method=arm,reference='probcover',metric=m,n=n,mean_pp=diff.mean(),
                           wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),condition_pass=(diff.mean()>=.5-1e-10 and diff.gt(0).sum()>=4) if m=='mlp' else None))
    if result:
        pd.DataFrame(result).to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
