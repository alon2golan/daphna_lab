"""Audit matched outcomes, including missing cells, across both sealed banks and the local draw."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from hierarchy import Occupancy
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'graph_variance_weight_20261211'
CORE=['maxherding','uherding','probcover']
PAPER=CORE+['released_uherding','pc_calibrated','typiclust']
PARENTS=['maxherding','probcover']
ARMS=[s+'_'+p for p in PARENTS for s in ['multi','single']]
KEY=['condition','budget','seed','annotation_sha256','metric']
FOUR=[100,400,800,1400]


def save(path,df):
    tmp=path.with_suffix('.pending');df.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(path)


def unrepresented(bank):
    folder=HERE/bank
    tree_file=folder/'tree.npz'
    if not tree_file.exists():return
    with np.load(tree_file) as packed:tree=dict(packed)
    rows=[]
    for method in [*PARENTS,*ARMS]:
        if bank=='local_cifar':
            path=folder/((method+'_parent' if method in PARENTS else method)+'.npy')
            if not path.exists():continue
            order=np.load(path)
        else:
            path=folder/'orders'/(method+'.npz')
            if not path.exists():continue
            with np.load(path) as archive:order=archive['local']
        occ=Occupancy(tree,50 if bank=='imagenet50' else 100)
        for index,i in enumerate(order,1):
            occ.add(i)
            if index%100==0:
                rows.append(dict(method=method,budget=index,unrepresented_log_prior_mass=float(occ.weights(index,'multi').mean()-1),
                                 unrepresented_median_cut_mass=float(occ.weights(index,'single').mean()-1)))
    if rows:save(folder/'unrepresented_mass.csv',pd.DataFrame(rows))


def gather(bank):
    folder=HERE/bank
    unrepresented(bank)
    inputs=[]
    if bank=='local_cifar':
        for p in [*folder.glob('*_native.csv'),*folder.glob('*_nearest.csv')]:
            inputs.append(pd.read_csv(p))
        baseline=pd.concat([pd.read_csv(PRIOR/'portable_full'/f) for f in ('native.csv','nearest.csv')])
        controls=CORE
    else:
        truth=pd.read_csv(PRIOR/'accuracy.csv')
        truth=truth[truth.bank.eq(bank)&truth.method.isin(PAPER)]
        baseline=truth.melt(id_vars=['method','condition','budget','seed','annotation_sha256'],value_vars=['mlp','one_nn'],var_name='metric',value_name='accuracy').dropna(subset=['accuracy'])
        controls=PAPER
        for filename,metric in [(p,'mlp') for p in (folder/'native').glob('*.csv')]+[(p,'one_nn') for p in folder.glob('candidate_nn_*.csv')]:
            frame=pd.read_csv(filename)
            inputs.append(frame[frame.method.isin(ARMS)].rename(columns={metric:'accuracy'}).assign(metric=metric))
    if not inputs: return
    frame=pd.concat(inputs,ignore_index=True)
    assert not frame.duplicated(KEY+['method']).any()
    base=baseline[baseline.method.isin(controls)].pivot(index=KEY,columns='method',values='accuracy')
    candidates=frame.pivot(index=KEY,columns='method',values='accuracy')
    records=[]
    for arm in ARMS:
        if arm not in candidates:continue
        vals=candidates[arm].dropna()
        parent=arm.split('_')[1]
        available=base.reindex(vals.index)
        if available[CORE].isna().any().any():raise ValueError(f'Missing original core reference for {bank}, {arm}')
        comparators=[(method,[method]) for method in controls]+[('strongest_three',CORE)]
        if bank!='local_cifar':comparators.append(('strongest_paper',PAPER))
        if arm.startswith('multi_') and ('single_'+parent) in candidates:
            cmp='single_'+parent;available=available.copy()
            available[cmp]=candidates[cmp].reindex(vals.index);comparators.append((cmp,[cmp]))
        for label,methods in comparators:
            refs=available.reindex(columns=methods)
            take=refs.notna().all(axis=1)
            if not take.any():continue
            refs=refs.loc[take];y=vals.loc[take];best=refs.max(axis=1)
            records.append(pd.DataFrame(dict(accuracy=y,ref_accuracy=best,delta_pp=(y-best).round(6),
                    winning_reference=refs.idxmax(axis=1))).reset_index().assign(arm=arm,reference=label))
    paired=pd.concat(records,ignore_index=True)
    save(folder/'paired.csv',paired)
    summaries=[]
    for scope,keep in [('native_screen',paired.metric.eq('mlp')&paired.budget.isin(FOUR)),
                       ('clean_full',paired.condition.eq('clean')&paired.metric.eq('mlp')),
                       ('nearest',paired.metric.eq('one_nn'))]:
        sub=paired[keep]
        s=sub.groupby(['arm','reference','condition']).delta_pp.agg(n='size',wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=scope;s['complete']=s.n.eq(4 if scope=='native_screen' else 14)
        summaries.append(s)
    summary=pd.concat(summaries,ignore_index=True)
    save(folder/'summary.csv',summary)
    expectation=[]
    classes=50 if bank=='imagenet50' else 100
    for arm in ARMS:
        parent=arm.split('_')[1]
        raw=paired[paired.arm.eq(arm)&paired.reference.eq(parent)&paired.metric.eq('one_nn')]
        clean=raw[raw.condition.eq('clean')].set_index('budget')
        if clean.empty:continue
        for rate in [20,30,40,50]:
            noisy=raw[raw.condition.eq(f'sym{rate}')].set_index('budget')
            for b in clean.index.intersection(noisy.index):
                direct=float(clean.loc[b,'delta_pp'])
                expectation.append(dict(arm=arm,parent=parent,budget=b,rate=rate,clean_delta_pp=direct,
                    expected_delta_pp=direct*(1-rate/100*classes/(classes-1)),realized_delta_pp=float(noisy.loc[b,'delta_pp'])))
    if expectation:save(folder/'symmetric_1nn_expectation.csv',pd.DataFrame(expectation))
    diag=[]
    for parent in PARENTS:
        path=folder/(parent+'_audit.json')
        if not path.exists(): continue
        audit=json.loads(path.read_text())
        for arm,info in audit['arms'].items():
            checks=pd.DataFrame(info['same_history']).assign(arm=arm)
            checks['shared_parent_by_endpoint']=checks.endpoint.map({int(k):v for k,v in info['overlap_parent'].items()})
            checks['shared_multi_single_by_endpoint']=checks.endpoint.map({int(k):v for k,v in audit.get('overlap_multi_single',{}).items()})
            diag.append(checks)
    if diag:save(folder/'score_and_order_agreement.csv',pd.concat(diag))
    return summary


def show(q,expected=None):
    if not len(q):return '—'
    result=f"{int(q.wins.sum())}/{int(q.n.sum())}, {np.average(q.mean_pp,weights=q.n):+.2f}"
    if expected and len(q)<expected: result+=f" ({len(q)}/{expected} rates)"
    return result


def report():
    lines=['# Hierarchical occupancy results','', 'Giving more weight to unrepresented clusters improves the original ProbCover on clean CIFAR-100 SimCLR and ImageNet50 BYOL. One cut gives comparable CIFAR accuracy and a larger ImageNet gain. Across all 14 clean ImageNet budgets both variants still trail the strongest published acquisition baseline. The symmetric CIFAR gain over the strongest core control changes across annotation draws.','', 'Entries give strict wins / paired budget cells and mean original-classifier accuracy difference in percentage points. The strongest core reference is chosen separately per condition and budget from MaxHerding, classifier U-Herding and ProbCover. Each included condition has a complete four-budget comparison. A dash denotes an unmeasured or inapplicable comparison.','',
           '| Bank | Arm | Clean vs parent | Clean vs strongest core | Clean, 14 budgets vs core | Symmetric 20–50% vs core | Asymmetric 20–50% vs core | Human vs core |','|---|---|---:|---:|---:|---:|---:|---:|']
    tree_rows=[];pass_rows=[];against_single=[];interval_rows=[];mass_rows=[];nearest_rows=[];parent_rows=[];tie_rows=[]
    bank_names={'simclr':'CIFAR-100 SimCLR, sealed','imagenet50':'ImageNet50 BYOL','local_cifar':'CIFAR-100 SimCLR, local draw'}
    for bank in ['simclr','imagenet50','local_cifar']:
        s=gather(bank)
        if s is None:continue
        d=s[s.complete]
        for arm in ARMS:
            v=d[d.arm.eq(arm)];q=v[v.scope.eq('native_screen')]
            core=q[q.reference.eq('strongest_three')];parent=arm.split('_')[1]
            pieces=[q[q.reference.eq(parent)&q.condition.eq('clean')],core[core.condition.eq('clean')],
                    v[v.scope.eq('clean_full')&v.reference.eq('strongest_three')],core[core.condition.str.startswith('sym')],
                    core[core.condition.str.startswith('asym')],core[core.condition.eq('cifar100n')]]
            lines.append('| '+bank_names[bank]+' | '+arm+' | '+' | '.join(show(x,4 if i in (3,4) else None) for i,x in enumerate(pieces))+' |')
            direct=q[q.reference.eq(parent)]
            parent_rows.append('| '+bank_names[bank]+' | '+arm+' | '+' | '.join([
                show(direct[direct.condition.eq('clean')]),show(v[v.reference.eq(parent)&v.scope.eq('clean_full')]),
                show(direct[direct.condition.str.startswith('sym')],4),show(direct[direct.condition.str.startswith('asym')],4),
                show(direct[direct.condition.eq('cifar100n')])])+' |')
            if arm.startswith('multi_'):
                single=q[q.reference.eq('single_'+parent)];paper=q[q.reference.eq('strongest_paper')]
                long=v[v.scope.eq('clean_full')&v.reference.eq('strongest_paper')]
                vs=[show(single[single.condition.eq('clean')]),show(single[single.condition.str.startswith('sym')],4),
                    show(paper[paper.condition.eq('clean')]),show(long)]
                against_single.append('| '+bank_names[bank]+' | '+arm+' | '+' | '.join(vs)+' |')
            neighbor=v[v.scope.eq('nearest')&v.reference.eq('strongest_three')]
            nearest_rows.append('| '+bank_names[bank]+' | '+arm+' | '+' | '.join([
                show(neighbor[neighbor.condition.eq('clean')]),show(neighbor[neighbor.condition.str.startswith('sym')],4),
                show(neighbor[neighbor.condition.str.startswith('asym')],4),show(neighbor[neighbor.condition.eq('cifar100n')])])+' |')
            for row in core[(core.wins>=3)&(core.mean_pp>=.5)].itertuples():
                pass_rows.append((bank,arm,row.condition,row.wins,row.mean_pp))
        af=HERE/bank/'score_and_order_agreement.csv'
        if af.exists():
            a=pd.read_csv(af)
            for arm in ['multi_maxherding','multi_probcover']:
                sub=a[a.arm.eq(arm)]
                if not len(sub):continue
                late=sub[sub.start>0]
                for b in (100,400,800,1400):
                    row=sub[sub.endpoint.eq(b)]
                    if row.empty: continue
                    r=row.iloc[0]
                    tree_rows.append(f"| {bank} | {arm} | {b} | {r.target_mean_abs:.3f} | {100*r.target_fraction_different:.1f}% | {r.score_rank_correlation:.3f} | {r.shared_parent_by_endpoint:.0f} | {r.shared_multi_single_by_endpoint:.0f} |")
        for f in (HERE/bank).glob('clean_intervals_*.csv'):
            intervals=pd.read_csv(f)
            for r in intervals[intervals.scope.eq('full')].itertuples():
                interval=(f"{r.mean_pp:+.2f} [{r.lo95_pp:+.2f}, {r.hi95_pp:+.2f}]" if pd.notna(r.mean_pp)
                          else f"{r.available}/{r.required} paired prediction sets available")
                interval_rows.append(f"| {bank_names[bank]} | {r.arm} | {r.reference} | {interval} |")
        mass_file=HERE/bank/'unrepresented_mass.csv'
        if mass_file.exists():
            mass=pd.read_csv(mass_file).set_index(['method','budget'])
            for p in PARENTS:
                arms=[p,'multi_'+p,'single_'+p]
                if not all((m,1400) in mass.index for m in arms):continue
                values=[100*mass.loc[(m,1400),'unrepresented_log_prior_mass'] for m in arms]
                mass_rows.append(f"| {bank_names[bank]} | {p} | "+' | '.join(f'{x:.2f}%' for x in values)+' |')
        tie_file=HERE/bank/'plain_gain_path.csv'
        if tie_file.exists():
            t=pd.read_csv(tie_file)
            for r in t[(t.budget==1400)&t.method.ne('probcover')].itertuples():
                tie_rows.append(f'| {bank_names[bank]} | {r.method} | {r.original_choice:,} | {r.alternative_raw_tie:,} | {r.lower_raw_degree:,} | {r.mean_raw_degree_forgone:.2f} |')
    lines+=['','The sealed banks use their original feature bytes and annotation realizations. The local CIFAR bank uses a separate validated extraction and a fresh synthetic draw. Human labels are the fixed, aligned CIFAR-100N vector. Local native evaluation has four budgets.','',
            '## Comparisons passing the four-budget screen','']
    lines+=[f'- {b}, {m}, {c}: {w}/4, {gain:+.2f} pp.' for b,m,c,w,gain in pass_rows] or ['No complete condition currently passes three strict wins and mean +0.5 pp against the strongest core reference.']
    lines+=['','## Strict direct-parent comparisons','', 'Each arm uses its original unweighted MaxHerding or ProbCover as reference in this table.', '',
            '| Bank | Arm | Clean, four budgets | Clean, 14 budgets | Symmetric 20–50% | Asymmetric 20–50% | Fixed CIFAR-100N |',
            '|---|---|---:|---:|---:|---:|---:|',*parent_rows]
    lines+=['','## Does integrating across scales improve on one cut?','',
        'The six-reference comparison extends the core with released U-Herding, calibrated ProbCover and TypiClust on the original sealed feature banks.', '',
        '| Bank | Multiscale arm | Clean vs single cut | Symmetric vs single cut | Clean vs six references | Clean, 14 budgets vs six references |',
        '|---|---|---:|---:|---:|---:|',*against_single]
    if interval_rows:
        lines+=['','## Matched clean-test intervals','', 'Mean native accuracy change in percentage points across all 14 budgets, with 95% class-stratified bootstrap intervals. Each resampled clean test image contributes all its budget predictions together; the interval conditions on the selected trajectories.','',
            '| Bank | Arm | Reference | Mean [95% interval], pp |','|---|---|---|---:|',*interval_rows]
        original_replay=HERE/'imagenet50/clean_parent_replay_probcover.json'
        refit_interval=HERE/'imagenet50/clean_refit_intervals_probcover.csv'
        if original_replay.exists():
            proof=json.loads(original_replay.read_text())
            exact=sum(row['exact'] for row in proof.values())
            drift=max(abs(row['replay']-row['original']) for row in proof.values())
            lines+=['',f'ImageNet50 archived ProbCover kept scalar accuracies. A fresh fit on each identical label set matched the archived scalar at {exact}/14 budgets, with a maximum absolute difference of {drift:.2f} pp. Equal scalars also do not identify the original per-image predictions.']
        if refit_interval.exists():
            refit=pd.read_csv(refit_interval)
            preferred=refit[refit.scope.eq('all_14')]
            for r in preferred.itertuples():
                lines.append(f'- {r.arm} against the fresh ProbCover refit, all 14 budgets: {r.mean_pp:+.2f} pp [{r.lo95_pp:+.2f}, {r.hi95_pp:+.2f}].')
    lines+=['','## Raw cosine 1NN','', 'Strict wins and mean percentage-point change versus the pointwise strongest core 1NN reference across all 14 budgets.', '',
            '| Bank | Arm | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed CIFAR-100N |','|---|---|---:|---:|---:|---:|',*nearest_rows]
    expected_files=[HERE/b/'symmetric_1nn_expectation.csv' for b in ['simclr','local_cifar']]
    if all(f.exists() for f in expected_files):
        a,b=(pd.read_csv(f) for f in expected_files)
        a=a[a.arm.eq('multi_probcover')].groupby('rate')[['expected_delta_pp','realized_delta_pp']].mean()
        b=b[b.arm.eq('multi_probcover')].groupby('rate').realized_delta_pp.mean()
        shared=a.index.intersection(b.index)
        lines+=['', 'For a fixed acquisition and uniform wrong-class flips at rate p, the nearest anchor gives the correct test label with probability 1−p if it was originally right and p/(C−1) if it was wrong. Consequently the expected 1NN gain versus a fixed parent is the clean gain multiplied by 1−pC/(C−1). At noise rates of 20–50% this multiplier is positive, so the expected sign matches the clean 1NN sign at every budget. This average over annotation draws applies to these fixed orders and raw 1NN. The refitted MLP and label-adaptive U-Herding use separate measured results. [Earlier exact-noise evaluation](../adaptive_coverage/noise_expectation/README.md)', '',
            '| CIFAR multiscale ProbCover vs original ProbCover | Expected gain, pp | Original draw, pp | Independent draw, pp |','|---|---:|---:|---:|']
        for rate in shared:
            lines.append(f'| Symmetric {rate}% | {a.loc[rate,"expected_delta_pp"]:+.2f} | {a.loc[rate,"realized_delta_pp"]:+.2f} | {b.loc[rate]:+.2f} |')
    lines+=['','## Multiscale versus median-cut occupancy','',
       'Scores are compared on the multiscale arm’s identical selected history at the start of each batch. Overlap counts compare completed orders at the endpoint. The target-weight difference is averaged over all eligible images. Rank correlation compares the candidate acquisition scores.', '',
       '| Bank | Arm | Endpoint | Mean absolute weight difference | Different weights | Score rank correlation | Shared with parent | Shared with single scale |',
       '|---|---|---:|---:|---:|---:|---:|---:|',*tree_rows,'',
       '[Frozen classification and acquisition protocol](PROTOCOL.md)']
    replay=[]
    for arm in ARMS:
        a=HERE/'simclr'/'orders'/(arm+'.npz');b=HERE/'local_cifar'/(arm+'.npy')
        if a.exists() and b.exists():
            with np.load(a) as data:original=data['local']
            local=np.load(b)
            replay.append(dict(arm=arm,ordered_matches=int(np.sum(original==local)),
                          selected_set_matches=int(len(np.intersect1d(original,local))),budget=len(local)))
    if replay:
        save(HERE/'cifar_replay.csv',pd.DataFrame(replay))
        lines+=['', 'The two CIFAR clean readouts use the same training identities and clean test images. The overlap audit separately checks exact order positions and the selected sets. [CIFAR acquisition overlap](cifar_replay.csv)']
    if mass_rows:
        lines+=['','## Unrepresented target mass after 1,400 labels','', 'Each entry is the probability that a uniformly sampled eligible image belongs to an unrepresented cluster when the cut is drawn from the study’s log-scale prior.', '',
                '| Bank | Parent | Parent order | Multiscale order | Median-cut order |','|---|---|---:|---:|---:|',*mass_rows]
    if tie_rows:
        lines+=['','## How often weighted ProbCover changes a raw decision','', 'Before each of the 1,400 choices, recompute original unweighted ProbCover on that arm’s identical history. The first three counts sum to 1,400. A lower-degree selection covers fewer previously uncovered raw targets than the original argmax on that same step.','',
                '| Bank | Arm | Same image | Different best-degree tie | Lower raw degree | Mean raw targets forgone per selection |','|---|---|---:|---:|---:|---:|',*tie_rows]
    for bank,label in bank_names.items():
        file=HERE/bank/'tree.json'
        if file.exists():
            counts=json.loads(file.read_text())['splits'];limit=counts.get('iteration_limit',0)
            if limit:lines+=['',f'{label} had {limit} of {sum(counts.values()):,} bisections reach the prespecified 100-iteration limit.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__': report()
