"""Strictly pair experiments on bank, seed, label vector, metric and label budget."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from assignment import ARMS,BUDGETS,CASES,PARENTS,validate

ROOT=Path(__file__).resolve().parent
MASS=ROOT.parent/'class_mass_transport_20261212'
sys.path.insert(0,str(MASS))
spec=importlib.util.spec_from_file_location('previous_controls',MASS/'report.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
KEY=prior.KEY
BANKS=prior.BANKS
FOUR=prior.FOUR
COLS=[*KEY,'method','accuracy','membership_key','test_count']


def save(name,data):
    dst=ROOT/name;tmp=dst.with_suffix('.pending')
    data.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(dst)


def collect():
    rows=[]
    for bank in BANKS[1:]:
        for scope,metric in [('nearest','one_nn'),('native','mlp')]:
            for path in (ROOT/bank/scope).glob('*.csv'):
                d=pd.read_csv(path)
                if len(d):rows.append(d.rename(columns={metric:'accuracy'}).assign(metric=metric)[COLS])
    fresh=ROOT/'fresh_simclr/accuracy.csv'
    if fresh.exists():rows.append(pd.read_csv(fresh).assign(bank='fresh_simclr')[COLS])
    if not rows:return pd.DataFrame()
    q=pd.concat(rows,ignore_index=True)
    assert not q.duplicated(KEY+['method']).any() and q.method.isin(ARMS).all() and q.seed.eq(0).all()
    return q


def digest(first,second):
    h=hashlib.sha256()
    for v in [first,second]:
        a=np.ascontiguousarray(v,dtype=np.int64);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def histories():
    mechanism=[];overlap=[]
    for bank in BANKS:
        parent=ROOT/bank
        for p in (parent/'traces').glob('*.json'):
            case,arm=p.stem.split('_',1)
            for line in json.loads(p.read_text()):
                mechanism.append(dict(bank=bank,condition=case,method=arm,budget=line['previous_budget']+100,
                    optimal_votes=line['optimal_votes'],groups_seen=line['represented_groups'],classes_seen=line['represented_classes'],
                    fraction_pool_weights_changed_by_bijection=line['same_history_fraction_weight_changed'],
                    min_weight=line['weight_range'][0],max_weight=line['weight_range'][1],
                    same_history_batch_overlap=line.get('same_history_ablation_batch_overlap'),
                    cumulative_parent_overlap=line['overlap_with_direct_parent']))
        for case in CASES:
            for family in PARENTS:
                orders=[]
                for arm in ('assignment_'+family,'row_'+family):
                    file=(parent/'orders'/f'{case}_{arm}.npz') if bank=='fresh_simclr' else (parent/'evaluation/orders'/case/f'{arm}.npz')
                    if not file.exists():break
                    with np.load(file) as z:orders.append(z['local'])
                if len(orders)==2:
                    for b in BUDGETS:
                        overlap.append(dict(bank=bank,condition=case,family=family,budget=b,
                             shared_global_and_row=len(np.intersect1d(orders[0][:b],orders[1][:b])),
                             equal_positions=int(np.sum(orders[0][:b]==orders[1][:b]))))
    return pd.DataFrame(mechanism),pd.DataFrame(overlap)


def simclr_alignment():
    local=ROOT/'fresh_simclr/partition.npz';sealed=ROOT/'simclr/partition.npz'
    if not local.exists() or not sealed.exists():return None
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
    with np.load(local) as a,np.load(sealed) as b:
        ids,i,j=np.intersect1d(a['eligible'],b['eligible'],return_indices=True)
        x,y=a['groups'][i].astype(np.int64),b['groups'][j].astype(np.int64)
        counts=np.bincount(100*x+y,minlength=10000).reshape(100,100)
        rows,classes=linear_sum_assignment(counts,maximize=True)
        audit=dict(common_eligible_rows=len(ids),same_eligible_order=np.array_equal(a['eligible'],b['eligible']),
                   aligned_cluster_agreement=float(counts[rows,classes].sum()/len(ids)),
                   adjusted_rand=float(adjusted_rand_score(x,y)),nmi=float(normalized_mutual_info_score(x,y)))
    (ROOT/'simclr_comparison.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def summarize(p):
    rows=[]
    for scope in ['primary','all']:
        data=p[p.budget.isin(FOUR)] if scope=='primary' else p
        grouped=pd.concat([data.assign(regime=data.condition),data[data.condition.str.startswith('sym')].assign(regime='symmetric'),
                           data[data.condition.str.startswith('asym')].assign(regime='asymmetric')])
        s=grouped.groupby(['bank','method','regime','metric','reference']).delta_pp.agg(
            cells='size',wins=lambda v:v.gt(0).sum(),ties=lambda v:v.eq(0).sum(),mean_pp='mean').reset_index()
        exp=np.full(len(s),14)
        if scope=='primary':exp.fill(4)
        else:exp[(s.metric.eq('mlp') & (s.regime.ne('clean')|s.bank.eq('fresh_simclr'))).to_numpy()]=4
        s['expected']=exp*np.where(s.regime.isin(['symmetric','asymmetric']),4,1)
        s['complete']=s.cells.eq(s.expected);s['scope']=scope;rows.append(s)
    return pd.concat(rows,ignore_index=True)


def run(verify):
    actual=collect()
    if actual.empty:return False
    save('accuracy.csv',actual)
    refs=prior.references()
    pivot=pd.concat([actual,refs],ignore_index=True).pivot(index=KEY,columns='method',values='accuracy')
    pieces=[]
    labels={'strongest_three':list(prior.CORE),'strongest_eight':list(prior.PAPER),
        'strongest_eight_and_readouts':[*prior.PAPER,'matched_external_readouts'],**{r:[r] for r in prior.PAPER}}
    for m in ARMS:
        family=m.rsplit('_',1)[1]
        comparisons=dict(labels,direct_parent=[PARENTS[family]])
        if m.startswith('assignment'):comparisons['independent_row']=['row_'+family]
        for name,methods in comparisons.items():
            if not set([m,*methods]).issubset(pivot):continue
            pair=pivot[[m,*methods]].dropna()
            if pair.empty:continue
            best=pair[methods].max(axis=1)
            pieces.append(pd.DataFrame(dict(method=m,reference=name,accuracy=pair[m],reference_accuracy=best,
                winning_reference=pair[methods].idxmax(1),delta_pp=(pair[m]-best).round(6))).reset_index())
    pairs=pd.concat(pieces,ignore_index=True)
    cold=pairs[pairs.budget.eq(100)&pairs.reference.isin(['direct_parent','independent_row'])]
    assert (cold.delta_pp.abs()<1e-5).all(),cold[cold.delta_pp.abs().ge(1e-5)]
    save('paired.csv',pairs)
    summary=summarize(pairs);save('summary.csv',summary)
    m,o=histories()
    if len(m):save('mechanism.csv',m)
    if len(o):save('overlap.csv',o)
    gate=[]
    for (bank,case,arm),part in pairs[pairs.method.str.startswith('assignment')&(pairs.metric=='mlp')&pairs.budget.isin(FOUR)].groupby(['bank','condition','method']):
        if any(len(part[part.reference==r])!=4 for r in ['direct_parent','independent_row']):continue
        external='strongest_three' if bank=='fresh_simclr' else 'strongest_eight'
        def values(ref):
            v=part[part.reference==ref]
            return int(v.delta_pp.gt(0).sum()),v.delta_pp.mean(),len(v)
        d,dm,_=values('direct_parent');r,rm,_=values('independent_row');e,em,n=values(external)
        gate.append(dict(bank=bank,condition=case,method=arm,parent_wins=d,parent_mean_pp=dm,row_wins=r,row_mean_pp=rm,
                     direct_and_row_gate=(d==3 and r==3 and min(dm,rm)>=0.5),external_panel=external,external_cells=n,
                     external_wins=e,external_mean_pp=em,external_gate=(n==4 and e>2 and em>=.5)))
    gate=pd.DataFrame(gate)
    if len(gate):save('gate.csv',gate)
    expected=2928
    if verify:
        assert len(actual)==expected,(len(actual),expected)
        assert len(m)==39*4*13 and len(o)==39*2*14 and len(gate)==39*2
        for bank in BANKS:
            if bank=='fresh_simclr':replays=[json.loads((ROOT/bank/(family+'_replay.json')).read_text())['ordered_unit_replay'] for family in PARENTS]
            else:
                rep=json.loads((ROOT/bank/'replay.json').read_text())
                replays=[rep[method]['ordered_unit_replay'] for method in PARENTS.values()]
            assert replays==[1400,1400]
            for (case,arm),d in actual[actual.bank.eq(bank)].groupby(['condition','method']):
                path=ROOT/bank/('orders/'+case+'_'+arm+'.npz' if bank=='fresh_simclr' else f'evaluation/orders/{case}/{arm}.npz')
                with np.load(path) as z:ids,rows,known=z['local'],z['rows'],z['known']
                assert len(ids)==len(np.unique(ids))==len(np.unique(rows))==len(known)==1400
                assert len(d[d.metric=='one_nn'])==14
                assert len(d[d.metric=='mlp'])==(14 if (case=='clean' and bank!='fresh_simclr') else 4)
                for v in d.itertuples():assert digest(rows[:v.budget],known[:v.budget])==v.membership_key
        stats=dict(actual_scores=len(actual),native=int(actual.metric.eq('mlp').sum()),one_nn=int(actual.metric.eq('one_nn').sum()),
                   histories=39*4,verified_two_parent_orders_on_four_banks=8,active_rounds=len(m),
                   theoretical_checks=validate(),candidate_setting_gates=int(gate.direct_and_row_gate.sum()),
                   joint_setting_gates=int((gate.direct_and_row_gate&gate.external_gate).sum()))
        (ROOT/'verification.json').write_text(json.dumps(stats,indent=2)+'\n')
    lines=['# One-more-vote assignment acquisition','',
        'Each image’s weight counts the classes that could become optimal matches for its fixed spherical cluster after one extra label of that class. Each weighted image sits in the original MaxHerding or ProbCover objective. An independent-row control removes the one-to-one class constraint and changes nothing else. [Protocol and formula](PROTOCOL.md)','',
        'Strict wins / available native checkpoints and mean accuracy gain, percentage points. Strongest eight is the per-cell maximum of raw MaxHerding, classifier U-Herding, raw ProbCover, released U-Herding, calibrated ProbCover, TypiClust, original NPC and weighted NPC. Fresh SimCLR has three distinct matched paper controls. Noise groups combine four rates at 100, 400, 800 and 1,400 labels. Clean sealed banks use all 14 budgets. All arms share the starting 100 labels with their own direct parent.','',
        '| Bank | Method | Regime | vs parent | vs independent rows | vs strongest panel |',
        '|---|---|---|---:|---:|---:|']
    for bank in BANKS:
        for method in ARMS:
            for regime in ['clean','symmetric','asymmetric','cifar100n']:
                sub=summary[(summary.bank==bank)&(summary.regime==regime)&(summary.method==method)&(summary.metric=='mlp')&
                            (summary.scope==('all' if regime=='clean' and bank!='fresh_simclr' else 'primary'))]
                if not len(sub):continue
                def fmt(ref):
                    d=sub[sub.reference==ref]
                    if not len(d):return '—'
                    v=d.iloc[0];return f'{v.wins}/{v.cells}, {v.mean_pp:+.2f}'
                lines.append('| '+' | '.join([bank,method,regime,fmt('direct_parent'),fmt('independent_row'),
                    fmt('strongest_three' if bank=='fresh_simclr' else 'strongest_eight')])+' |')
    lines+=['','Fixed-feature clustering and representativeness have established low-budget precedents. TypiClust selects typical examples from underrepresented clusters. Here a different, explicitly tested hypothesis weights targets by possible cluster-to-class identities. [Hacohen, Dekel and Weinshall, ICML 2022](https://proceedings.mlr.press/v162/hacohen22a.html) · [Bodó, Minier and Csató, AISTATS workshop](https://proceedings.mlr.press/v16/bodo11a.html)']
    lines+=['',f'Collected {len(actual):,}/{expected:,} evaluator scores. A budget counts once per noise vector, evaluator, order and bank. Per-budget rows preserve ties and underlying reference names. [All paired scores](paired.csv) · [Applied gates](gate.csv) · [Score and decision changes](mechanism.csv) · [Set overlaps](overlap.csv)']
    if len(m):
        mech=m[m.method.str.startswith('assignment') & m.budget.isin([200,800,1400])]
        lines+=['','## Changes in selected images','',
             '| Batch ending at | Completed trajectories | Targets with different weights under one-to-one constraint | Common selections out of 100 on identical history |',
             '|---:|---:|---:|---:|']
        for budget,q in mech.groupby('budget'):
            lines.append(f"| {budget:,} | {len(q)} | {100*q.fraction_pool_weights_changed_by_bijection.mean():.1f}% | {q.same_history_batch_overlap.mean():.1f} |")
    ci_files=list(ROOT.glob('*/nearest_intervals.csv'))
    if ci_files:
        ci=pd.concat([pd.read_csv(f) for f in ci_files],ignore_index=True)
        save('nearest_interval_summary.csv',ci)
        lines+=['','## Symmetric noise under cosine 1NN','',
            'Mean change with a paired 95% test-image interval across all 56 budgets and rates. Each image’s correctness difference is averaged over the 56 evaluations before calculating the class-stratified interval. It reflects fixed-history test-image uncertainty. [All 1NN intervals](nearest_interval_summary.csv)','',
            '| Bank | Method | vs parent | vs independent rows | vs strongest three |','|---|---|---:|---:|---:|']
        for (bank,arm),part in ci[ci.regime.eq('symmetric')].groupby(['bank','method']):
            def interval(reference):
                v=part[part.reference.eq(reference)].iloc[0]
                return f'{v.mean_pp:+.2f} [{v.lower_95_pp:+.2f}, {v.upper_95_pp:+.2f}]'
            lines.append('| '+' | '.join([bank,arm,interval('parent'),interval('row_ablation'),interval('best_three')])+' |')
    alignment=simclr_alignment()
    if alignment:
        lines+=['',f"The fresh and sealed SimCLR reconstructions share {alignment['common_eligible_rows']:,} eligible training rows. Matching cluster IDs across platforms gives {100*alignment['aligned_cluster_agreement']:.2f}% agreement. Synthetic annotation draws are independent. Clean and official human labels are shared."]
    partitions=[]
    for bank in BANKS:
        proof=ROOT/bank/'posthoc_partition.json'
        if proof.is_file():partitions.append(json.loads(proof.read_text()))
    if partitions:
        lines+=['','## How closely do clusters match classes?','',
                'After freezing all acquisition histories on a bank, we used its clean training labels to measure the best possible cluster-to-class mapping over the eligible pool. This diagnostic never enters acquisition or evaluation.','',
                '| Bank | Distinct classes that dominate a cluster | Classes in bank | Best one-to-one accuracy | Independent cluster majority accuracy |','|---|---:|---:|---:|---:|']
        for part in partitions:
            lines.append(f"| {part['bank']} | {part['distinct_modal_classes']} | {part['classes']} | {100*part['best_bijection_purity']:.2f}% | {100*part['independent_row_purity']:.2f}% |")
    if len(gate):
        lines+=['',f'{int(gate.direct_and_row_gate.sum())}/{len(gate)} available settings clear the prespecified joint direct-parent and row-ablation threshold. {int((gate.direct_and_row_gate&gate.external_gate).sum())}/{len(gate)} also clear their external panel threshold.']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('rows',len(actual),'of',expected,'native',int(actual.metric.eq('mlp').sum()),'gates',len(gate),flush=True)
    return len(actual)==expected


if __name__=='__main__':run('--verify' in sys.argv)
