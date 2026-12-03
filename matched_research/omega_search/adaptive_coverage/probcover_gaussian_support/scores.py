"""Separate direct paper, refresh-timing and first-batch controls for the Gaussian ablation."""
import argparse
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
AC=HERE.parent
ARMS=('pc_per_pick_h','pc_frozen_h')
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')
HERD=('maxherding','uherding','bootstrap')
COMPS={ARMS[0]:('probcover',ARMS[1],'per_pick_uncovered_support',*HERD),
       ARMS[1]:('probcover','uncovered_support',*HERD)}
KEY=['seed','condition','budget','annotation_sha256']
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def observations(metric,partial):
    per_pick='one_nn.csv' if metric=='one_nn' else 'accuracy.csv'
    budgets=tuple(range(100,2001,100)) if metric=='one_nn' else (400,800,1200,1600,2000)
    specs=[(HERE/per_pick,ARMS),(AC.parent/'all_label/probcover_native.csv',('probcover',)),
           (AC/'per_pick_support'/per_pick,('per_pick_uncovered_support',)),
           (AC/'support/accuracy.csv',('uncovered_support',)),(AC.parent/'results/accuracy.csv',HERD)]
    chunks=[]
    for f,ms in specs:
        part=pd.read_csv(f)
        part=part[part.method.isin(ms)&part.budget.isin(budgets)]
        expected=pd.MultiIndex.from_product([CASES,ms,budgets],names=['condition','method','budget'])
        got=part.set_index(expected.names).index
        if got.has_duplicates or len(got.difference(expected)) or ((not partial or f.parent!=HERE) and len(got)!=len(expected)):
            raise ValueError(f'Incomplete {metric} grid in {f}')
        chunks.append(part)
    data=pd.concat(chunks,ignore_index=True)
    if (not data.seed.eq(0).all() or data.groupby('condition').annotation_sha256.nunique().ne(1).any()
            or not data.query('condition=="cifar100n"').annotation_sha256.eq(HUMAN).all()
            or data[[metric,'membership_key']].isna().any().any()):
        raise ValueError('Incompatible seed, held-out predictions, labeled membership or annotations')
    if metric=='one_nn':
        warm=data[data.budget.eq(100)&data.method.isin((*ARMS,'probcover'))]
        if warm.groupby('condition').membership_key.nunique().ne(1).any() or warm.groupby('condition')[metric].agg(lambda x:x.max()-x.min()).gt(.021).any():
            raise ValueError('The three matched paper first rounds differ')
    else:
        cached=pd.read_csv(HERE/'one_nn.csv')
        own=data[data.method.isin(ARMS)]
        verified=own.merge(cached,on=[*KEY,'method','membership_key'],validate='one_to_one',suffixes=('_native','_cpu'))
        if len(verified)!=len(own) or (verified.one_nn_native-verified.one_nn_cpu).abs().gt(.021).any():
            raise ValueError('Native model did not use the replayed acquisitions')
    pairs=[]
    for arm,refs in COMPS.items():
        x=data[data.method==arm][KEY+[metric]].rename(columns={metric:'candidate_accuracy'})
        for ref in refs:
            y=data[data.method==ref][KEY+[metric]].rename(columns={metric:'reference_accuracy'})
            g=x.merge(y,on=KEY,validate='one_to_one')
            g['method']=arm;g['reference']=ref;g['metric']=metric
            g['difference_pp']=(g.candidate_accuracy-g.reference_accuracy).round(5)
            pairs.append(g)
    return pd.concat(pairs,ignore_index=True)


def summarize(pairs):
    records=[]
    for (method,ref,metric),g in pairs[pairs.budget>=400].groupby(['method','reference','metric']):
        budget_count=5 if metric=='mlp' else 17
        passes={}
        groups={c:g[g.condition==c] for c in CASES}
        groups.update(all_symmetric=g[g.condition.str.startswith('sym')],all_asymmetric=g[g.condition.str.startswith('asym')],all_ten=g)
        for c,data in groups.items():
            n_conditions=1 if c in CASES else 10 if c=='all_ten' else 4
            if len(data)!=n_conditions*budget_count:
                continue
            d=data.difference_pp
            good=d.mean()>=.5-1e-10
            wins=int(d.gt(0).sum())
            is_neural=metric=='mlp'
            if c in CASES and is_neural:
                passes[c]=bool(good and wins>=4)
            n_pass=sum(passes.get(k,False) for k in data.condition.unique()) if is_neural else None
            records.append(dict(method=method,reference=ref,metric=metric,condition=c,n=len(data),candidate_accuracy=data.candidate_accuracy.mean(),
                reference_accuracy=data.reference_accuracy.mean(),mean_pp=d.mean(),wins=wins,ties=int(d.eq(0).sum()),condition_pass=passes.get(c),
                n_conditions_pass=n_pass,family_pass=(n_pass>=3 and good and wins>10) if is_neural and n_conditions==4 else None,
                broad_pass=(n_pass>=6 and good and wins>=26) if is_neural and c=='all_ten' else None))
    return pd.DataFrame(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    metrics=[m for m,f in [('one_nn','one_nn.csv'),('mlp','accuracy.csv')] if (HERE/f).is_file()]
    if not args.partial and set(metrics)!={'one_nn','mlp'}:
        raise ValueError('Both readouts required')
    pairs=pd.concat([observations(m,args.partial) for m in metrics],ignore_index=True)
    pairs.to_csv(HERE/'paired.csv',index=False,float_format='%.5f')
    outcome=summarize(pairs)
    if not outcome.empty:
        outcome.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
