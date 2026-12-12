"""Pair every cross-fitted classifier and deterministic calibration ablation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'prototype_prior_diffusion_20261212'
FRESH=ROOT.parent/'prototype_asymmetric_20261211/fresh_simclr'
PRIOR=(100,400,800,1400)
KEY=['condition','budget','seed','annotation_sha256']
GEOMETRY=['local','global','diffusion']
CS=[f'{p}_cs_{q}' for p in ('local','global') for q in ('matched','published')]
GATES=['zero_gate','constant_gate','local_post_blend']
OTHER=['global_prior','local_prior']
PAST=['uniform_prior','pooled_count','half','prior_only','global_post_blend']


def source(bank,table):
    if bank=='fresh_simclr':
        parents=pd.read_csv(FRESH/'accuracy.csv').set_index(KEY)
        old=pd.read_csv(FRESH/'paired.csv'); old=old[old.reference.isin(['maxherding','uherding','probcover','parent_1nn'])]
        inherited=parents[['simple']].join(old.pivot(index=KEY,columns='reference',values='reference_accuracy'))
        prior=pd.read_csv(PREVIOUS/'accuracy.csv').set_index(KEY).rename(columns={'post_blend':'global_post_blend'})
        inherited=inherited.join(prior.reindex(columns=PAST))
        external=['simple','parent_1nn','maxherding','uherding','probcover']
    else:
        parents=pd.read_csv(PREVIOUS/'original/accuracy.csv');parents=parents[parents.bank.eq(bank)].set_index(KEY)
        external=['archived_external','maxherding','uherding','probcover','npc_original','weighted_npc_original']
        inherited=parents[[*external,*PAST]]
        for name in [*GEOMETRY,*CS,*OTHER,'local_post_blend']:
            diff=(parents.loc[table.index,name]-table[name]).abs()
            assert (diff<=100/table.test_count+1e-6).all(),(bank,name,diff.max())
    assert table.membership_key.equals(parents.loc[table.index].membership_key)
    return table.join(inherited),external


def main():
    raw=[];pairs=[];alternatives=[]
    for dest in (ROOT/'runs').glob('*'):
        files=sorted(dest.glob('accuracy-*.csv'))
        if not files:continue
        table=pd.concat([pd.read_csv(f) for f in files]).set_index(KEY);assert table.index.is_unique
        bank=dest.name;table,extern=source(bank,table);raw.append(table.reset_index())
        refs={m:[m] for m in [*GEOMETRY,*CS,*GATES,*OTHER,*extern,*PAST]}
        main_controls=[*GEOMETRY,*CS,*GATES,*OTHER]
        refs.update(best_component=['diffusion','local'],best_with_global=GEOMETRY,
                    strongest_published_graph=[*GEOMETRY,*CS],registered_non_native=main_controls,
                    full_registered=[*main_controls,*extern],all_with_prior_ablations=[*main_controls,*extern,*PAST])
        if bank=='fresh_simclr': refs['non_native_with_simple']=[*main_controls,'simple','parent_1nn']
        for method in ['gate',*GATES]:
            competitors=[*GEOMETRY,*CS,*OTHER,*extern]
            for ref,names in [('best_component',['local','diffusion']), ('all_external',competitors),
                              ('all_other_rules', [*competitors,*[m for m in ["gate",*GATES] if m!=method]])]:
                eligible=table[[method,*names]].dropna()
                gain=(eligible[method]-eligible[names].max(axis=1)).round(6)
                alternatives.append(pd.DataFrame(dict(bank=bank,candidate=method,reference=ref,delta_pp=gain)).reset_index())
        for name,cols in refs.items():
            valid=table[['gate',*cols]].dropna();winner=valid[cols].idxmax(axis=1);acc=valid[cols].max(axis=1)
            g=(valid.gate-acc).round(6)
            pairs.append(pd.DataFrame(dict(bank=bank,reference=name,winning_reference=winner,candidate_accuracy=valid.gate,
                                          reference_accuracy=acc,delta_pp=g)).reset_index())
    if not raw:return
    a=pd.concat(raw,ignore_index=True);p=pd.concat(pairs,ignore_index=True);assert not p.duplicated(['bank',*KEY,'reference']).any()
    tabs=[]
    for scope,budgets in [('four',PRIOR),('fourteen',range(100,1401,100))]:
        q=p[p.budget.isin(budgets)];synth=q[q.condition.str.startswith(('sym','asym'))]
        q=pd.concat([q.assign(regime=q.condition),synth.assign(regime=np.where(synth.condition.str.startswith('sym'),'symmetric','asymmetric'))])
        s=q.groupby(['bank','regime','reference']).delta_pp.agg(comparisons='size',wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=scope;s['complete']=s.comparisons.eq(s.regime.map(lambda c:len(budgets)*(4 if c in ('symmetric','asymmetric') else 1)))
        tabs.append(s)
    summary=pd.concat(tabs,ignore_index=True)
    for name,frame in [('accuracy',a),('paired',p),('summary',summary)]:
        path=ROOT/(name+'.csv');tmp=path.with_suffix('.pending');frame.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(path)
    alternatives=pd.concat(alternatives,ignore_index=True);alternatives=alternatives[alternatives.budget.isin(PRIOR)]
    synthetic=alternatives[alternatives.condition.str.startswith(('sym','asym'))]
    alternative_table=pd.concat([alternatives.assign(regime=alternatives.condition),synthetic.assign(regime=np.where(synthetic.condition.str.startswith('sym'),'symmetric','asymmetric'))])
    alternative_table=alternative_table.groupby(['bank','candidate','reference','regime']).delta_pp.agg(comparisons='size',wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
    alternative_table.to_csv(ROOT/'alternative_summary.csv',index=False,float_format='%.6f')
    gates={}
    for bank in a.bank.unique():
        group=summary[summary.bank.eq(bank)&summary.scope.eq('four')&summary.complete&summary.reference.eq('full_registered')]
        group=group[~group.regime.isin(['symmetric','asymmetric'])]
        passing=group[group.wins.ge(3)&group.mean_pp.ge(.5)].regime.tolist()
        gates[bank]=dict(completed=len(group),qualified=passing,advances=('clean' in passing or any(sum(c.startswith(f) for c in passing)>=3 for f in ('sym','asym'))))
    (ROOT/'decision.json').write_text(json.dumps(gates,indent=2)+'\n')

if __name__=='__main__':main()
