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


def historical(bank,base):
    names=[*NATIVE,'global','diffusion','released_uherding','pc_calibrated','typiclust','npc_original','weighted_npc_original']
    tables=[]
    for dirname in ('prototype_maxherding_20261211','prototype_asymmetric_20261211'):
        source=pd.read_csv(ROOT.parent/dirname/'paired.csv');source=source[source.bank.eq(bank)&source.reference.isin(names)]
        if 'sample' in source:source=source[source['sample'].eq('official_test')&source.candidate.eq('maxherding_local')]
        source=source.assign(test_count=2500 if bank=='imagenet50' else 10000)
        tables.append(source.pivot(index=KEY,columns='reference',values='reference_accuracy'))
    extra=tables[0].combine_first(tables[1]);over=base.index.intersection(extra.index)
    for col in set(base.columns)&set(extra.columns):
        check=pd.concat([base.loc[over,col],extra.loc[over,col]],axis=1).dropna()
        if len(check):np.testing.assert_allclose(check.iloc[:,0],check.iloc[:,1],atol=1e-5,rtol=0)
    return base.combine_first(extra)


def run():
    heads=pd.read_csv(ROOT.parent/'crossfitted_peer_gate_20261212/accuracy.csv');tables=[];pairs=[]
    for path in sorted(ROOT.glob('*/*/accuracy.csv')):
        raw=pd.read_csv(path);bank,selector=path.parts[-3:-1]
        if 'release_protocol' not in raw:continue
        assert raw.release_protocol.eq('historical_centered_start').all()
        assert raw.bank.eq(bank).all() and raw.selector.eq(selector).all() and not raw.duplicated(KEY).any()
        assert (path.parent/'author_replay.json').exists()
        group=raw.set_index(KEY);refs={'unit':['unit'],'half':['half']}
        if bank in ('stl21','stl22'):
            ctrl_file=ROOT/bank/'controls.csv'
            if ctrl_file.exists():
                controls=pd.read_csv(ctrl_file).set_index(KEY);common=controls.index.intersection(group.index)
                assert group.loc[common,'membership_key'].eq(controls.loc[common,'membership_key']).all()
                group=group.join(controls[HEAD])
            else:
                for col in HEAD:group[col]=np.nan
            local_native=pd.read_csv(ROOT.parent/'augmentation_stability_20261212/accuracy.csv');local_native=local_native[local_native.bank.eq('stl')&local_native['draw'].isin(group.draw.unique())]
            can=local_native[local_native.method.eq('maxherding')].set_index(KEY);common=can.index.intersection(group.index)
            assert group.loc[common,'membership_key'].eq(can.loc[common,'membership_key']).all()
            nu=local_native.pivot(index=KEY,columns='method',values='mlp').rename(columns={'unit':'probcover'})
            group=group.join(nu.reindex(columns=[*NATIVE,'released_uherding','typiclust']));refs.update({v:[v] for v in HEAD+NATIVE})
            refs.update(classifiers=['unit',*HEAD],native=NATIVE,registered=['unit',*HEAD,*NATIVE],wide_published=['unit',*HEAD,*NATIVE,'released_uherding','typiclust'])
        elif selector=='maxherding':
            old=heads[heads.bank.eq('fresh_simclr' if bank=='fresh' else bank)].set_index(KEY)
            common=old.index.intersection(group.index)
            assert group.loc[common,'membership_key'].eq(old.loc[common,'membership_key']).all()
            if bank!='fresh':old=historical(bank,old)
            cols=[*HEAD,*NATIVE,'npc_original','weighted_npc_original']
            if bank!='fresh':cols+=['released_uherding','pc_calibrated','typiclust']
            group=group.join(old.reindex(columns=cols));refs.update({v:[v] for v in HEAD+NATIVE})
            refs.update(classifiers=['unit',*HEAD],native=NATIVE,registered=['unit',*HEAD,*NATIVE])
            if bank!='fresh':
                refs['with_npc']=['unit',*HEAD,*NATIVE,'npc_original','weighted_npc_original']
                refs['wide_published']=['unit',*HEAD,*NATIVE,'npc_original','weighted_npc_original','released_uherding','pc_calibrated','typiclust']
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
    all_scores=pd.concat(tables,ignore_index=True);all_scores.to_csv(ROOT/'accuracy.csv',index=False,float_format='%.6f')
    previous=all_scores[all_scores.selector.eq('maxherding')&all_scores.budget.isin(FOUR)].dropna(subset=[*HEAD,*NATIVE]).copy()
    if len(previous):
        previous['regime']=previous.condition.str.replace(r'^(sym|asym)\d+$',lambda m:'symmetric' if m[1]=='sym' else 'asymmetric',regex=True)
        previous['delta_pp']=(previous.unit-previous[[*HEAD,*NATIVE]].max(axis=1)).round(6)
        previous.groupby(['bank','regime']).delta_pp.agg(comparisons='size',wins=lambda v:v.gt(0).sum(),ties=lambda v:v.eq(0).sum(),mean_pp='mean').reset_index().to_csv(ROOT/'published_parent.csv',index=False,float_format='%.6f')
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
    if any(x['bank']=='imagenet50' and x['reference']=='registered' and x['status']=='fail' for x in decision):
        row=s[s.scope.eq('fourteen')&s.bank.eq('imagenet50')&s.selector.eq('maxherding')&s.candidate.eq('mass')&s.reference.eq('unit')&s.regime.eq('symmetric')].iloc[0]
        lines[2:2]=[f'The cross-dataset criterion failed. On ImageNet50 with 20–50% symmetric noise, raw source mass beat the original Poisson classifier at {row.wins}/{row.comparisons} matched budgets and rates, averaging {row.mean_pp:+.2f} percentage points.','']
    for bank in ('fresh','simclr','byol','imagenet50','stl21','stl22'):
        for regime in ('clean','symmetric','asymmetric','cifar100n'):
            if bank in ('imagenet50','stl21','stl22') and regime=='cifar100n':continue
            p=s[s.bank.eq(bank)&s.scope.eq('four')&s.selector.eq('maxherding')&s.regime.eq(regime)]
            if p.empty:continue
            def cell(method,ref):
                q=p[p.reference.eq(ref)&p.candidate.eq(method)]
                if q.empty:return 'pending'
                a=q.iloc[0];return f'{a.wins}/{a.comparisons}, {a.mean_pp:+.2f}'+('' if a.complete else ' (partial)')
            lines.append(f'| {bank}, {regime} | '+' | '.join([cell('mass','unit'),cell('half','unit'),cell('mass','classifiers'),cell('mass','registered')])+' |')
    lines+=['','The primary sets use identical MaxHerding memberships across all graph and prototype heads. U-Herding and ProbCover MLPs have their own acquisitions and use matched annotation vectors, budgets and test images. Source-bank Correct & Smooth and all three historical native MLPs share four matched budgets. The independent SimCLR dataset has broader non-native control coverage. ProbCover is a separate within-order sensitivity experiment.','', '## All 14 budgets against the actual unit-source parent','', '| Bank and selection | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed human CIFAR-100N |','|---|---:|---:|---:|---:|']
    for (bank,selector),part in s[s.scope.eq('fourteen')&s.candidate.eq('mass')&s.reference.eq('unit')].groupby(['bank','selector']):
        values=[]
        for regime in ('clean','symmetric','asymmetric','cifar100n'):
            row=part[part.regime.eq(regime)]
            if row.empty:values.append('—');continue
            z=row.iloc[0];values.append(f'{z.wins}/{z.comparisons}, {z.mean_pp:+.2f}'+('' if z.complete else ' (partial)'))
        lines.append(f'| {bank}, {selector} | '+' | '.join(values)+' |')
    lines+=['', '## Released mixing rule and graph coverage','',
           'The July 2020 authors’ code starts its stopping-time walk with probabilities proportional to one minus each labeled image’s observed class frequency. The prototype source and shrinkage control use exactly that same stopping time. The initial attempt following the paper’s uniform-walk description is excluded. The degree-weighted mean and official CPU prediction replay are recorded per bank.','',
           '| Bank and order | Connected component sizes | Released times calculated | Unavailable cases | Largest difference vs authors at validation |','|---|---|---:|---:|---:|']
    for path in sorted(ROOT.glob('*/*/mixing.json')):
        mixing=json.loads(path.read_text());audit=path.parent/'author_replay.json';validation=json.loads(audit.read_text()) if audit.exists() else None
        if validation and validation['budget'] in {item['budget'] for item in mixing['finished']}:match=f"{validation['distinct_predictions']} / {validation['test_images']} labels"
        else:match='no validated evaluation yet'
        lines.append('| '+' | '.join([f'{path.parts[-3]}, {path.parts[-2]}',', '.join(str(n) for n in mixing['component_sizes']),str(len(mixing['finished'])),str(len(mixing['unavailable'])),match])+' |')
    lines+=['','In a disconnected graph, any unseeded component keeps zero probability at every iteration. If that component contains a node with global stationary probability above the published tolerance, the released stopping condition can never hold. The tables omit any such case and leave its graph intact. The BYOL diagnostic records separately 40 cases impossible for any number of iterations, 90 excluded analytically through 20,000 iterations, and 10 still failing at 20,000 actual iterations.','', '[Full 14-budget pairs](paired.csv) · [Per-rate tables](summary.csv) · [Published Poisson itself vs earlier references](published_parent.csv) · [Advancement decisions](decision.json) · [Separating within-class and between-class mass](class_balance/RESULTS.md).']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':run()
