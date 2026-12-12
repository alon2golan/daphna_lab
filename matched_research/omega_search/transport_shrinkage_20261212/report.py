"""Recalculate saved predictions and pair to the original published and same-membership controls."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
CORE=(100,400,800,1400)
ARMS=('parent','half','three_quarters','reliability')
BANKS=('simclr','byol','imagenet50')
SUP=('simple','global','one_nn_all','hu_pt_ncm','wu_weighted_knn','centered_angular')
AL=('maxherding','uherding','probcover','npc_original','weighted_npc_original','pc_calibrated','typiclust','released_uherding')
CS=('global_cs_matched','local_cs_matched','global_cs_published','local_cs_published')
DIAGNOSTIC=('uniform_prior','global_prior','local_prior','global_post_blend','local_post_blend','pooled_count','half','prior_only')


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return row['bank'],row['condition'],int(row['budget']),row['annotation_sha256']


def load_controls():
    lookup={}; memberships={}
    def put(row, name, value, require_membership=False):
        k=key(row)
        if require_membership:
            if k in memberships:
                assert memberships[k]==row['membership_key']
            memberships[k]=row['membership_key']
        study=lookup.setdefault(k,{})
        if name in study:
            assert abs(study[name]-float(value))<1e-4,(k,name,study[name],value)
        study[name]=float(value)
    for dataset in ['prototype_asymmetric_20261211','prototype_maxherding_20261211']:
        for row in records(BASE/dataset/'paired.csv'):
            if row.get('sample','official_test')=='official_test' and row['reference'] in (*SUP,*AL,'diffusion'):
                put(row,row['reference'],row['reference_accuracy'])
    for row in records(BASE/'graph_variance_weight_20261211/released_controls/accuracy.csv'):
        put(row,'released_uherding',row['mlp'])
    for bank in BANKS:
        for data in ['prototype_maxherding_20261211','prototype_asymmetric_20261211']:
            for r in records(BASE/data/bank/'accuracy.csv'):
                if r.get('sample','official_test')=='official_test' and r.get('draw','0')=='0':
                    put(r,'local',r['local'],True)
                    for name in ('global','simple','one_nn_all'):
                        put(r,name,r[name],True)
        for r in records(BASE/'prototype_readout_controls_20261211'/bank/'accuracy.csv'):
            if r.get('sample','official_test')=='official_test':
                put(r,r['method'],r['accuracy'],True)
        for r in records(BASE/'prototype_prior_diffusion_20261212/original'/bank/'accuracy.csv'):
            put(r,'diffusion',r['archived_diffusion'],True)
            for name in CS:
                put(r,name,r[name],True)
            for name in DIAGNOSTIC:
                put(r,'prior_study_'+name,r[name],True)
        for r in records(BASE/'posterior_label_cs_20261212'/bank/'accuracy.csv'):
            if r.get('draw','0')=='0':
                for name in ('parent','posterior','mean_only','seed_only','uniform'):
                    put(r,'posterior_study_'+name,r[name],True)
    return lookup,memberships


def save(path,frame):
    temp=path.with_suffix('.pending')
    frame.to_csv(temp,index=False,float_format='%.6f')
    temp.replace(path)


def regime(condition):
    if condition.startswith('asym'):return 'asymmetric'
    if condition.startswith('sym'):return 'symmetric'
    return condition


def build(verify=False):
    lookup,members=load_controls()
    accuracy=[];pairs=[];intervals=[];audit={}
    for bank in BANKS:
        base=ROOT/bank
        truthfile=base/'official_test_truth.npy'
        truth=np.load(truthfile) if truthfile.is_file() else None
        targets={}
        receipts=[json.loads(p.read_text()) for p in base.glob('inputs-*.json')]
        for r in receipts:
            if truth is not None:
                assert hashlib.sha256(np.ascontiguousarray(truth).view(np.uint8)).hexdigest()==r['test_labels_hash']
            for name in ['annotations','test_labels_hash','order_hash','train_hash','test_hash','transform']:
                assert r[name]==receipts[0][name]
        if receipts:
            audit[bank]={k:receipts[0][k] for k in ['train','test','transform','train_min','test_min','order_hash','annotations']}
        for path in sorted((base/'cells').glob('*.json')):
            cell=json.loads(path.read_text()); k=key(cell)
            assert k[0]==bank and k in lookup and members[k]==cell['membership_key']
            controls=dict(lookup[k]); scores=cell.pop('results')
            assert receipts[0]['annotations'][k[1]]==cell['annotation_sha256']
            with np.load(path.with_suffix('.npz')) as data:
                for arm in ARMS:
                    pred=data[arm+'_prediction']
                    assert len(pred)==cell['test_count'] and np.isin(pred,data['classes']).all()
                    if truth is not None:
                        np.testing.assert_allclose(100*np.mean(pred==truth),scores[arm]['accuracy'],atol=1e-8,rtol=0)
                    if truth is not None:
                        targets[k[1],k[2],arm]=(pred==truth).astype(np.int8)
                    assert len(data[arm+'_fraction'])==scores[arm]['represented_classes']
                    assert 0<=data[arm+'_fraction'].min()<=data[arm+'_fraction'].max()<=1
                    accuracy.append({**cell,'arm':arm,**scores[arm]})
            cs=[s for s in CS if s in controls]
            if k[2] in CORE: assert len(cs)==4,(k,cs)
            same=[s for s in (*SUP,'local','diffusion','maxherding',*CS) if s in controls]
            acquired=[s for s in AL if s in controls]
            assert len(same)>=7 and len(acquired)>=5,(k,same,acquired)
            controls.update({name:stats['accuracy'] for name,stats in scores.items()})
            groups={'parent':['parent'],'half':['half'],'three_quarters':['three_quarters'],
                    'best_fixed':['half','three_quarters'],'best_supervised':[s for s in (*SUP,'local','maxherding') if s in controls],
                    'diffusion':['diffusion'],'best_published_acquisition':acquired,'same_labels_available':same,
                    'all_external_available':list(dict.fromkeys([*same,*acquired]))}
            if cs:groups['best_cs']=cs
            if k[2] in CORE:
                groups['external_including_cs']=groups['all_external_available']
                groups['external_plus_prior_experiments']=list(dict.fromkeys([*groups['all_external_available'],*[s for s in controls if s.startswith(('prior_study_','posterior_study_'))]]))
            for arm in ARMS:
                for reference,names in groups.items():
                    if arm in names:continue
                    winner=max(names,key=controls.get)
                    delta=round(controls[arm]-controls[winner],6)
                    pairs.append({**cell,'arm':arm,'reference':reference,'reference_methods':'|'.join(names),
                                  'winner':winner,'accuracy':controls[arm],'reference_accuracy':controls[winner],'delta_pp':delta})
        expected=46 if bank=='imagenet50' else 50
        if receipts:
            count=sum(1 for r in accuracy if r['bank']==bank)//4
            audit[bank].update(cells=count,planned_cells=expected,independent_truth_recount=truth is not None,
                               strong_cs_primary_cells=sum(1 for row in pairs if row['bank']==bank and row['reference']=='best_cs' and row['arm']=='reliability'))
            if verify:
                assert count==expected and len(receipts)==6 and truth is not None
                assert audit[bank]['strong_cs_primary_cells']==expected-10
                for group in ('clean','symmetric','asymmetric','cifar100n'):
                    keys=sorted({(g,b) for g,b,a in targets if regime(g)==group})
                    if not keys:continue
                    for arm,control in [('reliability','parent'),('half','parent'),('reliability','half'),('three_quarters','parent')]:
                        diff=np.stack([targets[g,b,arm]-targets[g,b,control] for g,b in keys]).mean(0)
                        avg,lo,hi=ci(diff,truth)
                        intervals.append(dict(bank=bank,regime=group,arm=arm,reference=control,cells=len(keys),mean_pp=avg,lo95_pp=lo,hi95_pp=hi))
        elif verify:
            raise AssertionError(bank+' has no receipts')
    if not pairs:return
    df=pd.DataFrame(pairs)
    primary=df[df.budget.isin(CORE)]
    regimes=primary[primary.condition.str.startswith(('sym','asym'))].copy()
    regimes['regime']=regimes.condition.map(regime)
    longer=df[df.condition.eq('clean')].assign(regime='clean_14')
    both=pd.concat([primary.assign(regime=primary.condition),regimes,longer])
    summaries=both.groupby(['bank','regime','arm','reference']).delta_pp.agg(n='size',wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
    save(ROOT/'accuracy.csv',pd.DataFrame(accuracy));save(ROOT/'paired.csv',df);save(ROOT/'summary.csv',summaries)
    if verify:
        save(ROOT/'intervals.csv',pd.DataFrame(intervals))
        (ROOT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    render(summaries,audit,df,pd.DataFrame(accuracy))


def ci(diff,truth):
    rng=np.random.default_rng(20261212)
    total=np.zeros(2000)
    for c in np.unique(truth):
        values=diff[truth==c]
        total+=values[rng.integers(len(values),size=(len(total),len(values)))].sum(1)
    return diff.mean()*100,*np.quantile(total*(100/len(truth)),[.025,.975])


def render(summary,audit,pairs,accuracy):
    lines=['# How much unlabeled mass should PT-MAP trust?','']
    if len(accuracy)==584:
        fx=pairs[(pairs.arm=='half')&(pairs.reference=='parent')].delta_pp
        ext=pairs[pairs.reference=='all_external_available'].groupby('arm').delta_pp
        mass=100*accuracy.groupby('arm').mean_fraction.mean()
        assert len(fx)==146 and ext.size().eq(146).all()
        lines+=[f'The released update gives the unlabeled center {mass.parent:.1f}% of the weight on average across the measured class means. Giving it 50% improved accuracy in {fx.gt(0).sum()}/{len(fx)} paired comparisons. The reliability rule averaged {mass.reliability:.1f}% and lost to the fixed half in all 100 CIFAR comparisons. Each transport arm scored {int(ext.apply(lambda x:x.gt(0).sum()).max())}/146 strict wins against the strongest external control.','']
    lines+=['Four classifiers use the same images, observed labels, training-pool transport and independent test queries. The only change is the fraction assigned to the unlabeled class mean. Fixed half means equal total hard and soft class mass. [Study design and formulas](PROTOCOL.md) · [20-epoch check against the official release](reference_cpu.json)','',
           'Each entry gives strict wins / paired budgets and mean accuracy difference in percentage points. Clean includes 100 through 1,400 labels. Symmetric and asymmetric each include four noise rates at 100, 400, 800 and 1,400 labels. The human condition has those four budgets.','',
           '| Bank | Condition | Reliability vs PT-MAP | Reliability vs best fixed fraction | Equal mass vs PT-MAP | Equal mass vs strongest external | Reliability vs strongest external |',
           '|---|---|---:|---:|---:|---:|---:|']
    def fmt(bank,group,arm,control):
        q=summary[(summary.bank==bank)&(summary.regime==group)&(summary.arm==arm)&(summary.reference==control)]
        if q.empty:return '—'
        v=q.iloc[0];return f'{v.wins}/{v.n}, {v.mean_pp:+.2f}'
    for bank in BANKS:
        if bank not in audit:continue
        for group in ['clean_14','symmetric','asymmetric','cifar100n']:
            if group=='cifar100n' and bank=='imagenet50':continue
            ref='all_external_available' if group=='clean_14' else 'external_including_cs'
            entries=[fmt(bank,group,a,c) for a,c in [('reliability','parent'),('reliability','best_fixed'),('half','parent'),('half',ref),('reliability',ref)]]
            lines.append('| '+bank+' | '+group+' | '+' | '.join(entries)+' |')
    lines+=['','External comparisons use the maximum available each budget. They include raw MaxHerding, classifier U-Herding, ProbCover, available published acquisition controls, same-label supervised and graph-diffusion classifiers, and both published and matched Correct & Smooth configurations at all four primary budgets. Ten additional clean budgets omit Correct & Smooth. Methods represented per cell and winning references are saved in the paired file.']
    lines+=['','| Bank | Training rows | Test rows | Train minimum | Preprocessing | Completed cells |','|---|---:|---:|---:|---|---:|']
    for bank,a in audit.items():
        lines.append(f"| {bank} | {a['train']:,} | {a['test']:,} | {a['train_min']:.4g} | {a['transform']}, normalize, separate train means, normalize | {a['cells']}/{a['planned_cells']} |")
    lines+=['','[All paired results](paired.csv) · [Per-rate summaries](summary.csv) · [Absolute accuracy and transport diagnostics](accuracy.csv)']
    if (ROOT/'intervals.csv').exists():lines+=['','[Paired 95% test-image intervals](intervals.csv) condition on the fitted models and annotation vectors. Test images, stratified by class, are resampled jointly across all budget predictions.']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    build('--verify' in sys.argv)
