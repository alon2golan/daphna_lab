"""Join original-bank matched heads and native classifier references on label hashes."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
KEY = ['bank','condition','budget','seed','annotation_sha256']
CANDIDATES = ['global_prior','local_prior']
CORE = ['maxherding','uherding','probcover','npc_original','weighted_npc_original']
CS = [f'{head}_cs_{parameters}' for head in ('global','local') for parameters in ('matched','published')]
MATCHED = ['uniform_prior','pooled_count','half','prior_only','global_post_blend','local_post_blend']


def build():
    paths=list(ROOT.glob('original/*/accuracy.csv'))
    if not paths:
        return
    observed=pd.concat([pd.read_csv(p) for p in paths]).set_index(KEY)
    assert observed.index.is_unique
    assert ((observed.diffusion-observed.archived_diffusion).abs() <= 100/observed.test_count + 1.e-6).all()
    symmetric=pd.read_csv(BASE/'prototype_maxherding_20261211/paired.csv')
    symmetric=symmetric[symmetric['sample'].eq('official_test') & symmetric.bank.ne('tinyimagenet')]
    extra=pd.read_csv(BASE/'prototype_asymmetric_20261211/paired.csv')
    graph=pd.read_csv(BASE/'prototype_diffusion_control_20261211/paired.csv')
    graph=graph[graph.draw.eq(0) & graph.reference.eq('best_including_diffusion')]
    # Archive inputs are the original external panels; count-based priors and C&S were absent.
    all_previous=pd.concat([graph,extra[extra.reference.eq('complete_external')]])
    previous=all_previous.sort_values('reference_accuracy').drop_duplicates(KEY,keep='last').set_index(KEY)
    assert previous.loc[observed.index].reference_accuracy.notna().all()
    observed['archived_external']=previous.loc[observed.index].reference_accuracy
    observed['archived_winner']=previous.loc[observed.index].winning_reference
    for name in CORE:
        rows=pd.concat([symmetric[symmetric.reference.eq(name)],extra[extra.reference.eq(name)]])
        duplicate=rows.groupby(KEY).reference_accuracy.agg(['max','min'])
        assert ((duplicate['max']-duplicate['min']).abs()<1.e-5).all()
        reference=rows.drop_duplicates(KEY).set_index(KEY)
        observed[name]=reference.loc[observed.index].reference_accuracy
    for row in graph[graph.set_index(KEY).index.isin(observed.index)].to_dict('records'):
        index=tuple(row[k] for k in KEY)
        assert observed.at[index,'membership_key'] == row['membership_key']
    refs={k:[k] for k in dict.fromkeys([*CORE,'diffusion','local','global',*CS,*MATCHED,'archived_external',*CANDIDATES])}
    external=['archived_external','diffusion','global','local',*CS]
    refs.update(best_three_mlp=CORE[:3],best_previous_plus_heads=['archived_external','diffusion','global','local'],
                full_external=external,full_with_ablation=[*external,*MATCHED])
    rows=[]
    for candidate in CANDIDATES:
        for name,members in refs.items():
            if candidate in members:
                continue
            ref=observed[members].max(axis=1)
            winner=observed[members].idxmax(axis=1)
            winner=winner.mask(winner.eq('archived_external'),observed.archived_winner)
            gain=(observed[candidate]-ref).round(6)
            rows.append(pd.DataFrame(dict(candidate=candidate,reference=name,candidate_accuracy=observed[candidate],
                                          reference_accuracy=ref,winning_reference=winner,delta_pp=gain)).reset_index())
    pairs=pd.concat(rows,ignore_index=True)
    synthetic=pairs[pairs.condition.str.startswith(('sym','asym'))]
    full=pd.concat([pairs.assign(regime=pairs.condition),synthetic.assign(regime=np.where(synthetic.condition.str.startswith('sym'),'symmetric','asymmetric'))])
    stats=full.groupby(['bank','regime','candidate','reference']).delta_pp.agg(comparisons='size',wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
    stats['complete']=stats.comparisons.eq(stats.regime.map(lambda s:16 if s in ('symmetric','asymmetric') else 4))
    for name,df in [('accuracy',observed.reset_index()),('paired',pairs),('summary',stats)]:
        path=ROOT/'original'/(name+'.csv')
        temp=path.with_suffix('.pending');df.to_csv(temp,index=False,float_format='%.6f');temp.replace(path)


if __name__=='__main__':
    build()
