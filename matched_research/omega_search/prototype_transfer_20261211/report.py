"""Distinguish same-mask ablations from independently acquired end-to-end controls."""
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent
KEY=['condition','budget','seed','annotation_sha256']
NATIVE=['maxherding','uherding','probcover']
OPTIONAL=['pc_calibrated','released_uherding','typiclust']
SAME=['global','simple','one_nn_kept','npc_original']


def controls(bank,cells):
    indexed=cells.set_index(KEY)
    assert indexed.index.is_unique and indexed.index.get_level_values('seed').unique().tolist()==[0]
    table=indexed[['npc_original','weighted_npc_original','global','simple','one_nn_kept']].copy()
    if 'root_local' in indexed:table['root_global']=indexed.root_global
    def add(data,source,label,allow_partial=False):
        selected=data[data.method.eq(source)].set_index(KEY)
        if not selected.index.is_unique:raise ValueError(f'Duplicate {source} controls')
        table[label]=selected.mlp.reindex(table.index)
        if not allow_partial and table[label].isna().any():raise ValueError(f'Missing mandatory {source} score')
    standard=pd.read_csv(DATA/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv')
    for m in NATIVE:add(standard,m,m)
    calibrated=pd.read_csv(DATA/'balanced_coverage_20261211/pilot_accuracy.csv')
    add(calibrated[calibrated.bank.eq(bank)],'pc_calibrated','pc_calibrated',True)
    if bank=='byol':
        add(pd.read_csv(DATA/'adaptive_coverage/published_uherding/accuracy.csv'),'released_uherding_byol','released_uherding')
        add(pd.read_csv(DATA/'adaptive_coverage/partition/published_typiclust/accuracy.csv'),'typiclust','typiclust')
    extra=DATA/'prototype_paper_controls_20261211/accuracy.csv'
    if extra.is_file():
        frame=pd.read_csv(extra);frame=frame[frame.bank.eq(bank)]
        for method in OPTIONAL:
            part=frame[frame.method.eq(method)].set_index(KEY).mlp.reindex(table.index)
            if not part.notna().any():continue
            if method in table:
                overlap=part.notna()&table[method].notna()
                if (part.loc[overlap]-table.loc[overlap,method]).abs().max()>1e-5:raise ValueError('Different native parameters in overlapping archive')
                part=part.combine_first(table[method])
            table[method]=part
    return indexed,table


def report():
    result=[];availability=[]
    for bank in ('byol','simclr','imagenet50'):
        file=ROOT/bank/'accuracy.csv'
        if not file.exists():continue
        cells=pd.read_csv(file); a,table=controls(bank,cells)
        names=[*NATIVE,*OPTIONAL,'npc_original','weighted_npc_original','simple','one_nn_kept']
        used=[k for k in names if k in table]
        for cond in cells.condition.unique():
            subset=table.xs(cond,level='condition')
            for n in names:
                budgets=sorted(subset[n].dropna().index.get_level_values('budget')) if n in subset else []
                availability.append(dict(bank=bank,condition=cond,reference=n,budgets=len(budgets),available_budgets=' '.join(map(str,budgets))))
        for model,ablation in [('local','global'),('root_local','root_global')]:
            if model not in a:continue
            for name in [ablation,*used,'best_available']:
                if name=='best_available':
                    score=table[used].max(axis=1); actual=table[used].idxmax(axis=1)
                else:
                    score=table[name].dropna();actual=pd.Series(name,index=score.index)
                comp=('strongest_available' if name=='best_available' else
                      'same_retained' if name in [ablation,*SAME] else 'end_to_end')
                arm=a[model].reindex(score.index)
                result.append(pd.DataFrame(dict(candidate_accuracy=arm,reference_accuracy=score,
                    winning_reference=actual,delta_pp=(arm-score).round(6))).reset_index().assign(
                        bank=bank,candidate=model,reference=name,comparison=comp))
    paired=pd.concat(result,ignore_index=True)
    columns=['bank','candidate','reference','comparison',*KEY,'candidate_accuracy','reference_accuracy','winning_reference','delta_pp']
    paired[columns].to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    pd.DataFrame(availability).to_csv(ROOT/'availability.csv',index=False)
    group=['bank','candidate','reference','comparison','condition']; summaries=[]
    for label,budgets in [('100_1400',14),('100_400',4)]:
        sample=paired if budgets==14 else paired[paired.budget.le(400)]
        s=sample.groupby(group).delta_pp.agg(budgets='size',wins=lambda d:d.gt(0).sum(),ties=lambda d:d.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=label
        s['passed']=pd.array([pd.NA]*len(s),dtype='boolean')
        if budgets==14:
            full=s.budgets.eq(14);s.loc[full,'passed']=s.loc[full,'wins'].ge(12)&s.loc[full,'mean_pp'].round(6).ge(.5)
        summaries.append(s)
    summaries=pd.concat(summaries,ignore_index=True)
    summaries.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    write_results(summaries,pd.DataFrame(availability))


def write_results(summaries,availability):
    primary=summaries[summaries.candidate.eq('local')].set_index(['bank','condition','scope','reference'])
    conditions=['clean','sym20','sym30','sym40','sym50','cifar100n']
    text=['# NPC class prototypes across feature banks','',
        'All models use the original NPC purchase histories and released AUM masks for the prototype arm. The portable predictor normalizes features, estimates the fractional covariance transform from nearby eligible training examples, and chooses the closest retained class prototype by cosine. The global prototype differs only in the source of covariance. All official test sets are balanced across classes, so macro accuracy equals ordinary accuracy. There is one selection/noise seed per setting and budgets are nested.','',
        'The first two columns compare whole pipelines with the strongest available named control at each budget. This includes published acquisition policies on independently purchased labels and published readouts on identical retained NPC labels. The last two columns hold acquisition and the AUM-retained labels fixed. All gaps are percentage points.','',
        '| Bank / condition | vs strongest, 100–1,400 (wins) | vs strongest, 100–400 | vs original NPC head, 100–1,400 | vs global prototype, 100–1,400 (wins) |',
        '|---|---:|---:|---:|---:|']
    for bank in ('byol','simclr','imagenet50'):
        for c in conditions:
            idx=(bank,c,'100_1400','best_available')
            if idx not in primary.index:continue
            main=primary.loc[idx];short=primary.loc[(bank,c,'100_400','best_available')];g=primary.loc[(bank,c,'100_1400','global')];npc=primary.loc[(bank,c,'100_1400','npc_original')]
            text.append(f'| {bank} / {c} | {main.mean_pp:+.2f} ({int(main.wins)}/14) | {short.mean_pp:+.2f} | {npc.mean_pp:+.2f} | {g.mean_pp:+.2f} ({int(g.wins)}/14) |')
    text+=['','The local-versus-global ablation is positive in all five ImageNet50 settings, yet independent acquisition baselines are stronger there. For example, at 50% symmetric noise the original ImageNet50 AUM mask kept only 24 of 1,400 purchases and represented 13 of 50 classes. On CIFAR-100 the local component adds more on noisy BYOL than on SimCLR. On SimCLR global covariance wins the direct all-budget mean in every setting.','',
        'The historical +8.61 pp vs NPC and +1.38 pp vs matched global used Hellinger inputs, budgets 100–400, three separate BYOL acquisition seeds, and symmetric 30–50% noise. The present primary uses the same no-root rule on every bank. All three checked banks had nonnegative coordinates, allowing the original Hellinger version as a separate secondary result. `paired.csv` contains both variants and every available named baseline. `summary.csv` distinguishes full curves and the 100–400 diagnostic. `availability.csv` reports the measured budget list for each external control.','',
        'Conditional follow-up uses the smaller of two accuracies obtained from NPC and weighted NPC, with a separate test on validation images held out of acquisition and geometry. See [family and held-out results](confirmation/RESULTS.md).','']
    missing=availability[availability.budgets.lt(14)].groupby(['bank','reference']).budgets.agg(['min','max'])
    if len(missing):
        text+=['## Available native controls','', 'Controls below have fewer than 14 measured checkpoints in at least one condition. Counts are the minimum and maximum among those incomplete conditions. The remaining native controls have all 14.', '', '| Bank | Control | Measured budgets |','|---|---|---:|']
        for (bank,name),r in missing.iterrows():text.append(f'| {bank} | {name} | {int(r["min"])}–{int(r["max"])} |')
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':report()
