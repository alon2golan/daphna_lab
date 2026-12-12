"""Strict paired accuracy by annotation, classifier, held-out rows, and budget."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
KEY=['bank','condition','draw','seed','budget','annotation_sha256','test_count']
FOUR=(100,400,800,1400)
REFS={'unit_probcover':['unit'],'neighbor13':['neighbor'],'permuted':['permuted'],'maxherding':['maxherding'],
      'classifier_uherding':['uherding'],'released_uherding':['released_uherding'],'typiclust':['typiclust'],
      'best_three':['maxherding','uherding','unit'],'best_published':['maxherding','uherding','unit','released_uherding','typiclust'],
      'full_registered':['maxherding','uherding','unit','released_uherding','typiclust','neighbor','permuted']}

def main():
    raw=[];pairs=[];coverage=[];neighbor_pairs=[]
    for bank in ['cifar','stl']:
        files=list((R/bank/'native').glob('*.csv'))
        nn=R/bank/'nearest.csv';local=pd.read_csv(nn) if nn.exists() else None
        if files:
            table=pd.concat([pd.read_csv(f) for f in files]);assert not table.duplicated(KEY+['method']).any()
            manifest=json.loads((R/bank/'inputs.json').read_text())
            tag=table.condition+'_'+table.draw.astype(str)
            assert tag.map(manifest['annotations']).eq(table.annotation_sha256).all()
            assert table.seed.eq(0).all() and table.budget.isin(range(100,1401,100)).all()
            assert table.bank.eq(bank).all() and table.test_count.eq(10000 if bank=='cifar' else 8000).all()
            assert table.mlp.between(0,100).all() and table.epoch.between(0,300).all()
            if bank=='stl':assert table.epoch.eq(300).all()
            for metric in ['one_nn','mlp']:
                correct=table[metric]*table.test_count/100;np.testing.assert_allclose(correct,np.rint(correct),rtol=0,atol=1e-4)
            if local is not None:
                dual=table.merge(local,on=[*KEY,'method'],suffixes=('','_cpu'),validate='one_to_one')
                assert ((dual.one_nn-dual.one_nn_cpu).abs()<=100/dual.test_count+1e-6).all()
            raw.append(table)
            scores=table.melt(id_vars=KEY+['method'],value_vars=['mlp','one_nn'],value_name='accuracy',var_name='metric')
        else:scores=pd.DataFrame()
        if local is not None:
            addon=local.rename(columns={'one_nn':'accuracy'}).assign(metric='one_nn');scores=pd.concat([scores,addon]).drop_duplicates(KEY+['method','metric'])
        for metric,sub in scores.groupby('metric') if not scores.empty else []:
            wide=sub.pivot(index=KEY,columns='method',values='accuracy');coverage.append(sub.groupby('method').size().rename('cells').reset_index().assign(bank=bank,metric=metric));
            if metric=='mlp' and 'neighbor' in wide:
                for ref in ('unit_probcover','best_three','best_published','permuted'):
                    names=REFS[ref];common=wide.reindex(columns=['neighbor',*names]).dropna()
                    if not common.empty:
                        neighbor_pairs.append((common.neighbor-common[names].max(axis=1)).round(6).rename('delta_pp').reset_index().assign(reference=ref))
            if 'flip' not in wide:continue
            for ref,names in REFS.items():
                common=wide.reindex(columns=['flip',*names]).dropna();best=common[names].max(axis=1)
                if common.empty:continue
                pairs.append(pd.DataFrame(dict(metric=metric,reference=ref,candidate_accuracy=common.flip,reference_accuracy=best,
                                               winning_reference=common[names].idxmax(axis=1),delta_pp=(common.flip-best).round(6))).reset_index())
    if coverage:pd.concat(coverage).to_csv(R/'coverage.csv',index=False)
    if raw:pd.concat(raw).to_csv(R/'accuracy.csv',index=False,float_format='%.6f')
    if not pairs:return
    d=pd.concat(pairs,ignore_index=True);assert not d.duplicated([*KEY,'metric','reference']).any();d.to_csv(R/'paired.csv',index=False,float_format='%.6f');tabs=[]
    for scope,bs in [('four',FOUR),('fourteen',tuple(range(100,1401,100)))]:
        part=d[d.budget.isin(bs)];synth=part[part.condition.str.startswith(('sym','asym'))]
        p=pd.concat([part.assign(regime=part.condition),synth.assign(regime=np.where(synth.condition.str.startswith('sym'),'symmetric','asymmetric'))]);q=p.groupby(['bank','draw','metric','reference','regime']).delta_pp.agg(comparisons='size',wins=lambda g:g.gt(0).sum(),ties=lambda g:g.eq(0).sum(),mean_pp='mean').reset_index();q['scope']=scope;q['complete']=q.comparisons.eq(q.regime.map(lambda c:len(bs)*(4 if c in ('symmetric','asymmetric') else 1)));tabs.append(q)
    s=pd.concat(tabs);s.to_csv(R/'summary.csv',index=False,float_format='%.6f'); decisions=[]
    if neighbor_pairs:
        neighbor=pd.concat(neighbor_pairs);rows=[]
        for scope,bs in [('four',FOUR),('fourteen',tuple(range(100,1401,100)))]:
            part=neighbor[neighbor.budget.isin(bs)].copy()
            part['regime']=part.condition.str.replace(r'^(sym|asym)\d+$',lambda m:'symmetric' if m[1]=='sym' else 'asymmetric',regex=True)
            out=part.groupby(['bank','draw','regime','reference']).delta_pp.agg(comparisons='size',wins=lambda g:g.gt(0).sum(),ties=lambda g:g.eq(0).sum(),mean_pp='mean').reset_index()
            out['scope']=scope;out['complete']=out.comparisons.eq(out.regime.map(lambda c:len(bs)*(4 if c in ('symmetric','asymmetric') else 1)));rows.append(out)
        pd.concat(rows).to_csv(R/'neighbor_control.csv',index=False,float_format='%.6f')
    atomic=s[s.scope.eq('four')&s.metric.eq('mlp')&s.complete&~s.regime.isin(['symmetric','asymmetric'])]
    for (bank,draw),group in atomic.groupby(['bank','draw']):
        qualified=[];tested=[]
        for kind,part in group.groupby('regime'):
            q=part.set_index('reference')
            if not {'best_three','neighbor13','permuted'}<=set(q.index):continue
            tested.append(kind);base=q.loc['best_three']
            if base.wins>=3 and base.mean_pp>=.5 and q.loc[['neighbor13','permuted'],'mean_pp'].gt(0).all():qualified.append(kind)
        is_clean_draw=(bank=='cifar' and draw==0) or (bank=='stl' and draw==-1)
        observed_rates=sum(x.startswith('sym') for x in tested)
        passed_rates=sum(x.startswith('sym') for x in qualified)
        if is_clean_draw:
            status=('passed' if 'clean' in qualified else 'failed') if 'clean' in tested else 'pending'
        elif passed_rates>=3:
            status='passed'
        elif passed_rates+4-observed_rates<3:
            status='failed'
        else:
            status='pending'
        decisions.append(dict(bank=bank,draw=int(draw),tested=tested,qualified=qualified,advancement_condition='clean' if is_clean_draw else 'at least three symmetric rates',criteria_status=status,advance=status=='passed'))
    (R/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
if __name__=='__main__':main()
