"""Paired within‑membership source ablations and fully observed external ceilings."""
import csv,json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
FOUR=(100,400,800,1400)
KEY=['condition','budget','seed','annotation_sha256','test_count']
HEAD=['diffusion','local','global','local_cs_published','global_cs_published','local_cs_matched','global_cs_matched']
NATIVE=['maxherding','uherding','probcover']


def run():
    heads=pd.read_csv(ROOT.parent/'crossfitted_peer_gate_20261212/accuracy.csv');tables=[];pairs=[]
    for path in sorted(ROOT.glob('*/*/accuracy.csv')):
        raw=pd.read_csv(path);bank,selector=path.parts[-3:-1]
        assert raw.bank.eq(bank).all() and raw.selector.eq(selector).all() and not raw.duplicated(KEY).any()
        assert (path.parent/'author_replay.json').exists()
        group=raw.set_index(KEY);refs={'unit':['unit'],'half':['half']}
        if selector=='maxherding':
            old=heads[heads.bank.eq('fresh_simclr' if bank=='fresh' else bank)].set_index(KEY)
            common=old.index.intersection(group.index)
            assert group.loc[common,'membership_key'].eq(old.loc[common,'membership_key']).all()
            cols=[*HEAD,*NATIVE,'npc_original','weighted_npc_original']
            group=group.join(old[cols]);refs.update({v:[v] for v in HEAD+NATIVE})
            refs.update(classifiers=['unit',*HEAD],native=NATIVE,registered=['unit',*HEAD,*NATIVE])
            if bank!='fresh':refs['with_npc']=['unit',*HEAD,*NATIVE,'npc_original','weighted_npc_original']
        elif selector=='probcover' and bank=='fresh':
            ctrl=pd.read_csv(ROOT.parent/'graph_variance_weight_20261211/portable_full/native.csv')
            base=ctrl[ctrl.method.eq('probcover')&ctrl.metric.eq('mlp')].set_index(KEY)
            common=base.index.intersection(group.index)
            assert group.loc[common,'membership_key'].eq(base.loc[common,'membership_key']).all()
            group=group.join(base.accuracy.rename('probcover'));refs['probcover']=['probcover']
        tables.append(group.reset_index())
        for candidate in ('mass','half'):
            for ref,columns in refs.items():
                if candidate in columns:continue
                part=group[[candidate,*columns]].dropna();baseline=part[columns].max(axis=1)
                if not part.empty:
                    pairs.append(pd.DataFrame(dict(bank=bank,selector=selector,candidate=candidate,reference=ref,winning_reference=part[columns].idxmax(axis=1),
                                         candidate_accuracy=part[candidate],reference_accuracy=baseline,delta_pp=(part[candidate]-baseline).round(6))).reset_index())
    if not pairs:return
    pd.concat(tables,ignore_index=True).to_csv(ROOT/'accuracy.csv',index=False,float_format='%.6f')
    paired=pd.concat(pairs,ignore_index=True);paired.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f'); summaries=[]
    for scope,budgets in [('four',FOUR),('fourteen',tuple(range(100,1401,100)))]:
        cut=paired[paired.budget.isin(budgets)];syn=cut[cut.condition.str.startswith(('sym','asym'))]
        d=pd.concat([cut.assign(regime=cut.condition),syn.assign(regime=np.where(syn.condition.str.startswith('sym'),'symmetric','asymmetric'))]);g=d.groupby(['bank','selector','candidate','reference','regime']).delta_pp.agg(comparisons='size',wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
        g['scope']=scope;g['complete']=g.comparisons.eq(g.regime.map(lambda x:len(budgets)*(4 if x in ('symmetric','asymmetric') else 1)));summaries.append(g)
    s=pd.concat(summaries);s.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    primary=s[s.scope.eq('four')&s.candidate.eq('mass')&s.selector.eq('maxherding')&s.regime.isin(['sym20','sym30','sym40','sym50'])]
    decision=[]
    for (bank,ref),part in primary[primary.reference.isin(['unit','registered'])].groupby(['bank','reference']):
        part=part[part.complete];qual=part[part.wins.ge(3)&part.mean_pp.ge(.5)].regime.tolist();remaining=4-len(part)
        decision.append(dict(bank=bank,reference=ref,complete=part.regime.tolist(),passing=qual,status='pass' if len(qual)>=3 else ('fail' if len(qual)+remaining<3 else 'pending')))
    (ROOT/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    lines=['# Poisson source mass on fixed active labels','','Only the strength of each observed label changes. Every image is assigned to its nearest labeled image, including itself when labeled. A label representing twice the average number of training images injects twice the source of the original Poisson method. The graph, mixing time, class balancing and held-out prediction rule are identical in all arms. [Prospective protocol and formulas](PROTOCOL.md) · [Related methods](RELATED.md).','','Entries show strict paired wins, number of available checkpoints and mean gain in percentage points. The four primary budgets are 100, 400, 800 and 1,400. The classifier panel includes the unit-source parent, global/local prototypes, published graph diffusion and four published/matched Correct & Smooth heads. The full panel also requires native MaxHerding, U-Herding and ProbCover MLPs.','',
           '| Feature bank and regime | Raw mass vs unit | Half-shrunk vs unit | Raw vs strongest classifier | Raw vs full panel |','|---|---:|---:|---:|---:|']
    for bank in ('fresh','simclr','byol','imagenet50'):
        for regime in ('clean','symmetric','asymmetric','cifar100n'):
            if bank=='imagenet50' and regime=='cifar100n':continue
            p=s[s.bank.eq(bank)&s.scope.eq('four')&s.selector.eq('maxherding')&s.regime.eq(regime)]
            if p.empty:continue
            def cell(method,ref):
                q=p[p.reference.eq(ref)&p.candidate.eq(method)]
                if q.empty:return 'pending'
                a=q.iloc[0];return f'{a.wins}/{a.comparisons}, {a.mean_pp:+.2f}'+('' if a.complete else ' (partial)')
            lines.append(f'| {bank}, {regime} | '+' | '.join([cell('mass','unit'),cell('half','unit'),cell('mass','classifiers'),cell('mass','registered')])+' |')
    lines+=['','The primary sets use identical MaxHerding memberships across all graph and prototype heads. U-Herding and ProbCover MLPs have their own acquisitions and use matched annotation vectors, budgets and test images. Source-bank Correct & Smooth and all three historical native MLPs share four matched budgets. The independent SimCLR dataset has broader non-native control coverage. ProbCover is a separate within-order sensitivity experiment.','', '[Full 14-budget pairs](paired.csv) · [Per-rate tables](summary.csv) · [Advancement decisions](decision.json).']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':run()
