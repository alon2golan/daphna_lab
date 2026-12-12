"""Require matched source replay and the complete original external panel."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
KEY=['bank','selector','condition','draw','seed','budget','annotation_sha256','membership_key','test_count']
HEAD=['diffusion','local','global','local_cs_published','global_cs_published','local_cs_matched','global_cs_matched']
MLP=['maxherding','uherding','probcover']
FOUR=(100,400,800,1400)


def run():
    files=list(ROOT.glob('*/*/accuracy.csv'));base_file=ROOT.parent/'accuracy.csv'
    if not files or not base_file.exists():return
    data=pd.concat([pd.read_csv(p) for p in files]);assert not data.duplicated(KEY).any()
    original=pd.read_csv(base_file);paired=data.merge(original,on=KEY,suffixes=('','_old'),validate='one_to_one')
    for name in ('mass','unit'):np.testing.assert_allclose(paired[name],paired[name+'_old'],atol=1e-6,rtol=0)
    results=[]
    for (bank,selector),part in paired.groupby(['bank','selector']):
        refs={'unit':['unit'],'raw':['mass'],'half':['half'],'class_only':['class_only']}
        if selector=='maxherding':
            refs.update(external_classifiers=['unit',*HEAD],external_registered=['unit',*HEAD,*MLP],all_registered=['unit','mass','class_only',*HEAD,*MLP])
        elif selector=='probcover':refs['matched_published']=['unit','mass','class_only','probcover']
        for name in ('within','class_only'):
            for ref,methods in refs.items():
                if name in methods:continue
                common=part.dropna(subset=[name,*methods]);maximum=common[methods].max(axis=1)
                if len(common):results.append(common[KEY].assign(candidate=name,reference=ref,reference_winner=common[methods].idxmax(axis=1),candidate_accuracy=common[name],reference_accuracy=maximum,delta_pp=(common[name]-maximum).round(6)))
    if not results:return
    d=pd.concat(results);d.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f');summaries=[]
    for scope,budgets in [('four',FOUR),('fourteen',tuple(range(100,1401,100)))]:
        slab=d[d.budget.isin(budgets)];syn=slab[slab.condition.str.startswith(('sym','asym'))]
        q=pd.concat([slab.assign(regime=slab.condition),syn.assign(regime=np.where(syn.condition.str.startswith('sym'),'symmetric','asymmetric'))]);r=q.groupby(['bank','selector','candidate','reference','regime']).delta_pp.agg(comparisons='size',wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
        r['scope']=scope;r['complete']=r.comparisons.eq(r.regime.map(lambda x:len(budgets)*(4 if x in ('symmetric','asymmetric') else 1)));summaries.append(r)
    s=pd.concat(summaries);s.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f');g=s[s.scope.eq('four')&s.selector.eq('maxherding')&s.candidate.eq('within')&s.reference.eq('all_registered')&s.regime.isin(['sym20','sym30','sym40','sym50'])]
    status=[]
    for bank,grp in g.groupby('bank'):
        complete=grp[grp.complete];passed=complete[complete.wins.ge(3)&complete.mean_pp.ge(.5)].regime.tolist();status.append(dict(bank=bank,completed_rates=complete.regime.tolist(),passed=passed,status='pass' if len(passed)>=3 else 'fail' if len(passed)+4-len(complete)<3 else 'pending'))
    (ROOT/'decision.json').write_text(json.dumps(status,indent=2)+'\n')
    lines=['# Split Voronoi source weights by observed class','','Within-class weighting preserves the original total strength in every class. Class-only weighting changes only those totals. Both use the original finite solver, stopping time and held-out extension. Every row passed a replay of the original unit and raw weights. [Prospective formulas](PROTOCOL.md).','','Each cell gives strict wins/comparisons and mean percentage-point gain at the four primary budgets. The full panel includes the two native source controls, local/global prototypes, Iscen diffusion, both published and matched Correct & Smooth for each head, plus the MaxHerding, U-Herding and ProbCover MLPs.','',
           '| Bank and setting | Within vs unit | Class-only vs unit | Within vs raw | Within vs class-only | Within vs full panel |','|---|---:|---:|---:|---:|---:|']
    if any(row['bank']=='imagenet50' and row['status']=='fail' for row in status):
        x=s[s.scope.eq('four')&s.bank.eq('imagenet50')&s.selector.eq('maxherding')&s.candidate.eq('within')&s.regime.eq('symmetric')].set_index('reference')
        lines[2:2]=[f"Preserving class totals recovered {x.loc['raw','mean_pp']:+.2f} pp over raw source mass on the four ImageNet50 symmetric checkpoints. Its gain over uniform-source Poisson was {x.loc['unit','mean_pp']:+.2f} pp and it beat the full panel {x.loc['all_registered','wins']}/{x.loc['all_registered','comparisons']} times. This failed the cross-dataset criterion.",'']
    for bank in ('fresh','simclr','byol','imagenet50','stl21','stl22'):
        for kind in ('clean','symmetric','asymmetric','cifar100n'):
            p=s[s.scope.eq('four')&s.bank.eq(bank)&s.selector.eq('maxherding')&s.regime.eq(kind)]
            if p.empty:continue
            def val(a,b):
                q=p[p.candidate.eq(a)&p.reference.eq(b)]
                if q.empty:return 'pending'
                r=q.iloc[0];return f'{r.wins}/{r.comparisons}, {r.mean_pp:+.2f}'+('' if r.complete else ' (partial)')
            lines.append(f'| {bank}, {kind} | '+' | '.join([val('within','unit'),val('class_only','unit'),val('within','raw'),val('within','class_only'),val('within','all_registered')])+' |')
    lines+=['','## All 14 budgets against the unit-strength parent','','| Bank and order | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed human CIFAR-100N |','|---|---:|---:|---:|---:|']
    for (bank,selector),part in s[s.scope.eq('fourteen')&s.candidate.eq('within')&s.reference.eq('unit')].groupby(['bank','selector']):
        vals=[]
        for kind in ('clean','symmetric','asymmetric','cifar100n'):
            z=part[part.regime.eq(kind)]
            if z.empty:vals.append('—');continue
            r=z.iloc[0];vals.append(f'{r.wins}/{r.comparisons}, {r.mean_pp:+.2f}'+('' if r.complete else ' (partial)'))
        lines.append(f'| {bank}, {selector} | '+' | '.join(vals)+' |')
    lines+=['','[All 14-budget comparisons](paired.csv) · [Separate noise rates and orders](summary.csv) · [Prospective screen](decision.json).']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':run()
