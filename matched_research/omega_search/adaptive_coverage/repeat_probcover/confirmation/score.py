"""Keep released NPC readouts distinct and validate the targeted matched ProbCover folds."""
import argparse
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
AC=HERE.parents[1]
ARM='error_repeat_probcover'
FIXED='fixed_repeat_probcover'
CASES=('cifar100n','sym50','clean','asym40')
HEADS=(101,202)
BUDGETS=(400,800,1200,1600,2000)
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def npc_context():
    names=('npc','weighted_npc')
    keys=['condition','budget','annotation_sha256']
    selected=pd.read_csv(HERE.parent/'corrected_accuracy.csv')
    selected=selected[selected.condition.isin(CASES[:2]) & selected.budget.ge(400)]
    if len(selected)!=34 or not selected.seed.eq(0).all():
        raise ValueError('Wrong original discovery cohort')
    common=pd.read_csv(AC/'published_npc/accuracy.csv')
    if not common.seed.eq(0).all():
        raise ValueError('Unmatched shared classifier seed')
    released=pd.read_csv(AC.parent/'results/published.csv')
    rows=[]
    for label,source,col in [('all_labels_native_300_epoch',common,'mlp'),('released_aum_filtered_framework2_linear',released,'released_linear')]:
        ref=source[source.method.isin(names)]
        if 'filtered_readout_protocol' in ref and set(ref.filtered_readout_protocol)!={'released NPC AUM filter and Framework 2 linear classifier'}:
            raise ValueError('Incompatible published end-to-end protocol')
        data=selected[keys+['mlp']].rename(columns={'mlp':'candidate_accuracy'}).merge(ref[keys+['method',col]],on=keys,validate='one_to_many').rename(columns={'method':'reference',col:'reference_accuracy'})
        if len(data)!=68 or data.duplicated(keys+['reference']).any():
            raise ValueError('NPC contextual comparison incomplete')
        data['readout']=label
        data['difference_pp']=(data.candidate_accuracy-data.reference_accuracy).round(4)
        rows.append(data)
    paired=pd.concat(rows,ignore_index=True)
    paired.to_csv(HERE/'npc_paired.csv',index=False,float_format='%.5f')
    results=paired.groupby(['condition','reference','readout'],as_index=False).agg(mean_pp=('difference_pp','mean'),wins=('difference_pp',lambda x:x.gt(0).sum()),ties=('difference_pp',lambda x:x.eq(0).sum()),n=('difference_pp','size'))
    results.to_csv(HERE/'npc_context.csv',index=False,float_format='%.5f')


def confirmation(partial):
    own=pd.read_csv(HERE/'candidate_native.csv')
    ref=pd.read_csv(AC/'fresh_probcover/accuracy.csv')
    ref=ref[ref.scope.eq('five')&ref.condition.isin(CASES)]
    columns=['seed','noise_draw','condition','budget','method','annotation_sha256','membership_key','mlp','one_nn']
    data=pd.concat([own,ref],ignore_index=True)[columns]
    key=['seed','condition','method','budget']
    expected=pd.MultiIndex.from_product([HEADS,CASES,(ARM,FIXED,'probcover'),BUDGETS],names=key)
    have=data.set_index(key).index
    if (have.has_duplicates or len(have.difference(expected)) or (not partial and len(have)!=len(expected))
            or data.groupby(['seed','condition']).annotation_sha256.nunique().ne(1).any()
            or not data.query('condition=="cifar100n"').annotation_sha256.eq(HUMAN).all() or data[['mlp','one_nn','membership_key']].isna().any().any()):
        raise ValueError('Unmatched subset, seed, budget, or annotation vector')
    for c,group in data.groupby('condition'):
        if group.annotation_sha256.nunique()!=(1 if c in ('clean','cifar100n') else group.seed.nunique()):
            raise ValueError('Incorrect synthetic draw or fixed human/clean pairing')
    data.sort_values(key).to_csv(HERE/'accuracy.csv',index=False,float_format='%.5f')
    result=[]
    for (seed,c),g in data.groupby(['seed','condition']):
        if len(g)!=15:
            continue
        for metric in ('mlp','one_nn'):
            wide=g.pivot(index='budget',columns='method',values=metric)
            for reference in ('probcover',FIXED):
                diff=(wide[ARM]-wide[reference]).round(4)
                result.append(dict(seed=seed,condition=c,metric=metric,reference=reference,mean_pp=diff.mean(),wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),n=len(diff),condition_pass=bool(diff.mean()>=.5-1e-10 and diff.gt(0).sum()>=4)))
    if result:
        pd.DataFrame(result).to_csv(HERE/'summary.csv',index=False,float_format='%.5f')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['npc','confirmation'])
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    if args.mode=='npc':
        npc_context()
    else:
        confirmation(args.partial)
