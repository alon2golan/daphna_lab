import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent
KEY=['condition','budget','seed','annotation_sha256']


def load_prior():
    spec=importlib.util.spec_from_file_location('npc_paired',DATA/'prototype_transfer_20261211/report.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def ordinary(bank,arm):
    prior=load_prior(); npc=pd.read_csv(DATA/f'prototype_transfer_20261211/{bank}/accuracy.csv'); n,control=prior.controls(bank,npc)
    control=control.rename(columns={'simple':'npc_simple','one_nn_kept':'npc_one_nn_kept','global':'npc_global'}).drop(columns=['npc_global','root_global'],errors='ignore')
    archive=pd.read_csv(DATA/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv')
    max_history=archive[archive.method.eq('maxherding')].set_index(KEY).reindex(arm.index)
    assert (max_history.membership_key==arm.membership_key).all()
    np.testing.assert_allclose(arm.one_nn_all,max_history.one_nn,atol=.020001,rtol=0)
    for m in ['maxherding','uherding','probcover','npc','weighted_npc']:
        control[m+'_acquired_one_nn']=archive[archive.method.eq(m)].set_index(KEY).one_nn
    cal=pd.read_csv(DATA/f'consensus_probcover_20261211/{bank}/nearest.csv');control['pc_calibrated_one_nn']=cal[cal.method.eq('pc_calibrated')].set_index(KEY).one_nn
    if bank=='byol':
        for m,path in [('released_uherding','published_uherding'),('typiclust','partition/published_typiclust')]:
            scores=pd.read_csv(DATA/f'adaptive_coverage/{path}/accuracy.csv');control[m+'_one_nn']=scores.set_index(KEY).one_nn
    if bank=='imagenet50':
        scores=pd.read_csv(DATA/'consensus_target_20261211/imagenet50/paper_all_nn.csv');scores=scores[scores['split'].eq('official_test')&scores.metric.eq('macro')]
        for m in ['released_uherding','typiclust']:
            ref=scores[scores.reference.eq(m)].set_index('budget').reference_accuracy
            control[m+'_one_nn']=[ref.get(b,np.nan) if case=='clean' else np.nan for case,b,*_ in control.index]
    assert control[['maxherding','uherding','probcover','npc_original','weighted_npc_original']].reindex(arm.index).notna().all().all()
    return control.reindex(arm.index)


def tiny(bank,sample,arm):
    path=ROOT/bank/'references.csv'
    if not path.exists():return None
    refs=pd.read_csv(path);refs=refs[refs['sample'].eq(sample)]
    maxref=refs[refs.method.eq('maxherding')].set_index(KEY).reindex(arm.index)
    assert (maxref.membership_key==arm.membership_key).all()
    np.testing.assert_allclose(arm.one_nn_all,maxref.one_nn,atol=.020001,rtol=0)
    return refs.pivot(index=KEY,columns='method',values='one_nn').add_suffix('_acquired_one_nn').reindex(arm.index)


def paired_heads(bank,sample,arm):
    path=DATA/f'prototype_readout_controls_20261211/{bank}/accuracy.csv'
    if not path.exists():return pd.DataFrame(index=arm.index)
    scores=pd.read_csv(path)
    assert set(scores.bank)=={bank}
    rows=scores[scores['sample'].eq(sample)]
    if rows.empty:return pd.DataFrame(index=arm.index)
    assert not rows.duplicated(KEY+['method']).any()
    for name,group in rows.groupby('method'):
        assert name in ('wu_weighted_knn','hu_pt_ncm','centered_angular')
        matched=arm.loc[group.set_index(KEY).index]
        assert np.array_equal(group.membership_key,matched.membership_key)
        assert np.array_equal(group.test_count,matched.test_count)
    return rows.pivot(index=KEY,columns='method',values='accuracy').reindex(arm.index)


def compare(bank,sample,arm):
    controls=tiny(bank,sample,arm) if bank=='tinyimagenet' else ordinary(bank,arm)
    if controls is None:return []
    controls['simple']=arm.simple;controls['one_nn_all']=arm.one_nn_all
    registered=controls.copy()
    heads=paired_heads(bank,sample,arm)
    controls=controls.join(heads)
    labels=list(controls)
    controls['global']=arm['global']
    choices={m:controls[[m]] for m in [*labels,'global']};choices['best_available']=controls[labels]
    if bank=='tinyimagenet':choices['registered_tiny_screen']=registered
    if bank=='tinyimagenet' and sample=='official_test' and (ROOT/bank/'native.csv').exists():
        fits=pd.read_csv(ROOT/bank/'native.csv');native=fits.pivot(index=KEY,columns='method',values='mlp')
        assert not native.isna().any().any() and set(native)=={'maxherding','uherding','probcover','pc_calibrated','released_typiclust'}
        for m in native:choices[m+'_native']=native[[m]].rename(columns={m:m+'_native'})
        choices['best_native_plus_screen']=pd.concat([controls.loc[native.index,labels],native.add_suffix('_native')],axis=1)
    pairs=[]
    for name,group in choices.items():
        g=group.dropna(how='all')
        if g.empty:continue
        best=g.max(axis=1); a=arm.local.reindex(best.index); diff=(a-best).round(6)
        comp='strongest_available' if name.startswith('best_') or name=='registered_tiny_screen' else ('same_purchases' if name in ['maxherding','maxherding_native','one_nn_all','maxherding_acquired_one_nn','simple','global',*heads.columns] else 'end_to_end')
        pairs.append(pd.DataFrame(dict(candidate_accuracy=a,reference_accuracy=best,winning_reference=g.idxmax(axis=1),delta_pp=diff)).reset_index().assign(
            bank=bank,sample=sample,candidate='maxherding_local',reference=name,comparison=comp))
    return pairs


def report():
    parts=[]
    for bank in ['byol','simclr','imagenet50','tinyimagenet']:
        file=ROOT/bank/'accuracy.csv'
        if not file.is_file():continue
        a=pd.read_csv(file); assert set(a.seed)=={0}
        for sample,sub in a.groupby('sample'):
            data=sub.set_index(KEY);assert data.index.is_unique
            assert len(data)==(84 if bank in ['byol','simclr'] else 70)
            parts.extend(compare(bank,sample,data))
    out=pd.concat(parts,ignore_index=True)
    cols=['bank','sample','candidate','reference','comparison',*KEY,'candidate_accuracy','reference_accuracy','winning_reference','delta_pp']
    out[cols].to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    agg=[]
    for scope,budgets in [('100_1400',list(range(100,1401,100))),('100_400',[100,200,300,400]),('native_four',[100,400,800,1400])]:
        subset=out[out.budget.isin(budgets)]
        if scope=='native_four':subset=subset[subset.bank.eq('tinyimagenet')&subset.reference.eq('best_native_plus_screen')]
        s=subset.groupby(['bank','sample','candidate','reference','comparison','condition']).delta_pp.agg(budgets='size',wins=lambda d:d.gt(0).sum(),ties=lambda d:d.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=scope;s['passed']=pd.array([pd.NA]*len(s),dtype='boolean');full=s.budgets.eq(len(budgets))
        if scope!='100_400':s.loc[full,'passed']=s.loc[full,'wins'].ge(12 if scope=='100_1400' else 3)&s.loc[full,'mean_pp'].round(6).ge(.5)
        agg.append(s)
    stats=pd.concat(agg,ignore_index=True);stats.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    q=stats[stats.bank.eq('tinyimagenet')&stats['sample'].eq('official_test')&stats.scope.eq('100_1400')&stats.reference.eq('registered_tiny_screen')]
    if not q.empty:
        cases=['clean','sym20','sym30','sym40','sym50'];assert set(q.condition)==set(cases) and q.budgets.eq(14).all()
        gate=dict(native_conditions=[c for c in cases if q.loc[q.condition.eq(c),'passed'].item()],threshold='>=12/14 and >=0.50pp vs all Tiny 1NN references and SimpleShot')
        path=ROOT/'tinyimagenet/gate.json'
        if path.exists() and json.loads(path.read_text())!=gate:raise ValueError('Predefined Tiny screen changed')
        path.write_text(json.dumps(gate,indent=2)+'\n')


if __name__=='__main__':report()
