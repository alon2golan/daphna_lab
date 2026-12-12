"""Pair genuine histories to all archived scalar references on bank, noise, seed and budget."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from mass_projection import ARMS,CASES,check

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'graph_variance_weight_20261211'
BANKS=('fresh_simclr','simclr','byol','imagenet50')
CORE=('maxherding','uherding','probcover')
PAPER=(*CORE,'released_uherding','typiclust','pc_calibrated','npc_original','weighted_npc_original')
FOUR=(100,400,800,1400)
KEY=['bank','condition','budget','seed','annotation_sha256','metric']


def save(name,frame):
    f=HERE/name;tmp=f.with_suffix('.pending')
    frame.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(f)


def references():
    official=[]
    for f in [OLD/'archive_native.csv',OLD/'released_controls/accuracy.csv',*[OLD/b/'npc_native.csv' for b in BANKS[1:]]]:
        d=pd.read_csv(f)
        v=d.melt(id_vars=KEY[:-1]+['method'],value_vars=['one_nn','mlp'],var_name='metric',value_name='accuracy').dropna()
        official.append(v[v.method.isin(PAPER)])
    # Published transfers include actual additional asymmetric TypiClust and calibrated ProbCover readouts.
    for src in ['prototype_asymmetric_20261211','prototype_maxherding_20261211']:
        d=pd.read_csv(HERE.parent/src/'paired.csv')
        if 'sample' in d:d=d[d['sample'].eq('official_test')]
        d=d[d.reference.isin(PAPER)&d.bank.isin(BANKS[1:])].rename(columns={'reference':'method','reference_accuracy':'accuracy'}).assign(metric='mlp')
        official.append(d[KEY+['method','accuracy']])
    # Broader pipeline comparison at the four primary budgets; these heads need not
    # use the acquisition method's classifier and are not a one-component parent.
    stronger=pd.read_csv(HERE.parent/'prototype_prior_diffusion_20261212/original/accuracy.csv')
    scores=['archived_external','diffusion','local','global','global_cs_matched','global_cs_published','local_cs_matched','local_cs_published']
    stronger['method']='matched_external_readouts'
    stronger['accuracy']=stronger[scores].max(axis=1)
    official.append(stronger.assign(metric='mlp')[KEY+['method','accuracy']])
    full=OLD/'portable_full'
    for file in ['native.csv','nearest.csv']:
        q=pd.read_csv(full/file)
        official.append(q[q.method.isin(CORE)].assign(bank='fresh_simclr')[KEY+['method','accuracy']])
    a=pd.concat(official,ignore_index=True)
    g=a.groupby(KEY+['method']).accuracy.agg(['min','max'])
    assert (g['max']-g['min']).abs().max()<1e-4
    return a.drop_duplicates(KEY+['method'])


def collect():
    a=[]
    f=HERE/'fresh_simclr/accuracy.csv'
    if f.is_file():a.append(pd.read_csv(f).assign(bank='fresh_simclr'))
    for bank in BANKS[1:]:
        for sub,metric in [('nearest','one_nn'),('native','mlp')]:
            for file in (HERE/bank/sub).glob('*.csv'):
                table=pd.read_csv(file).rename(columns={metric:'accuracy'}).assign(metric=metric)
                assert table.bank.eq(bank).all() and table.method.isin([*ARMS,'uherding_replay']).all()
                a.append(table)
    if not a:return pd.DataFrame()
    d=pd.concat(a,ignore_index=True)
    assert not d.duplicated(KEY+['method']).any()
    d=d[KEY+['method','membership_key','accuracy']]
    for _,part in d.groupby(['bank','condition','budget','method']):
        assert part.membership_key.nunique()==1 and part.annotation_sha256.nunique()==1 and part.seed.eq(0).all()
    return d


def profiles():
    lines=[]
    for b in BANKS:
        paths=(HERE/b/'receipts').glob('*.json') if b=='fresh_simclr' else (HERE/b/'rounds').glob('*/*/*.json')
        for path in paths:
            s=json.loads(path.read_text())
            if s['arm'] not in ARMS:continue
            lines.append(dict(bank=b,case=s['case'],arm=s['arm'],budget=s.get('previous_budget',s.get('b'))+100,
                same_batch_overlap=s.get('shared_with_same_history_raw',s.get('same_history_shared')),
                cumulative_parent_overlap=s.get('shared_with_parent',s.get('cumulative_shared_with_archive')),
                raw_column_error=s['raw_class_error'],final_column_error=s['class_error'],iterations=s['iterations'],
                top_changes=s['top_class_changes'],mean_abs_weight_change=s['mean_abs_weight_change']))
    return pd.DataFrame(lines)


def parent_replay():
    rows=[]
    for bank in BANKS[1:]:
        for file in (HERE/bank/'nearest').glob('*_uherding_replay.csv'):
            score=pd.read_csv(file);case=score.condition.iloc[0]
            trace=[json.loads(p.read_text()) for p in (HERE/bank/'rounds'/case/'uherding_replay').glob('*.json')]
            if len(trace)!=13:continue
            rows.append(dict(bank=bank,condition=case,ordered_positions_matching_archive=100+sum(r['next_ordered_matches_archive'] for r in trace),
                common_final_members=int(score.loc[score.budget.eq(1400),'shared_raw_archive'].iloc[0]),
                original_head_rounds=sum(r['uses_archived_classifier'] for r in trace),rounds=len(trace),
                identity_weight_hashes=sum(r['raw_margin_sha256']==r['effective_margin_sha256'] for r in trace)))
    return pd.DataFrame(rows)


def membership(rows,labels):
    h=hashlib.sha256()
    for a in (rows,labels):
        v=np.ascontiguousarray(a,dtype=np.int64)
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def verify_fresh(accuracy):
    """Verify ordered labels against the original native fits even after the temporary bank expires."""
    cache=Path('/private/tmp/gv-full-simclr-20261211')
    peer=HERE.parent/'peer_margin_20261212/fresh_simclr'
    portable=OLD/'portable_full'
    manifest=json.loads((portable/'manifest.json').read_text())
    if (cache/'eligible_rows.npy').exists():
        eligible=np.load(cache/'eligible_rows.npy')
    else:
        with np.load(HERE.parent/'assignment_vote_20261212/fresh_simclr/partition.npz') as partition:
            eligible=partition['eligible']
    buffer=io.BytesIO()
    np.save(buffer,eligible)
    assert hashlib.sha256(buffer.getvalue()).hexdigest()==manifest['files']['eligible_rows']
    native=pd.read_csv(portable/'native.csv').query("method=='uherding'")
    pins=pd.read_csv(peer/'order_hashes.csv').query("method=='uherding'").set_index('condition')
    checked={}
    original_files=[]
    for case in CASES:
        draw=0 if case in ['clean','cifar100n'] else 2026121203
        pin=manifest['labels'][f'{case}_{draw}']
        assert pins.loc[case,'annotation_sha256']==pin
        for arm in ['uherding',*ARMS]:
            folder=peer/'u_replay' if arm=='uherding' else HERE/'fresh_simclr/orders'
            with np.load(folder/f'{case}_{arm}.npz') as bundle:
                local,rows,labels=bundle['local'],bundle['rows'],bundle['known']
            assert len(np.unique(local))==len(labels)==len(local)==1400
            assert 0<=local.min() and local.max()<len(eligible)
            np.testing.assert_array_equal(eligible[local],rows)
            if arm=='uherding':
                original=cache/'orders'/f'uherding_{case}_{draw}.npy'
                if original.exists():
                    np.testing.assert_array_equal(local,np.load(original))
                    original_files.append(case)
                assert hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()==pins.loc[case,'selected_rows_sha256']
                for b in range(100,1400,100):
                    cert=json.loads((peer/'rounds'/f'{case}_uherding_{b}.json').read_text())
                    assert cert['annotation_sha256']==pin and cert['input_labels']==b
                    np.testing.assert_array_equal(cert['picked_local_rows'],local[b:b+100])
                metrics=native[native.condition.eq(case)]
                assert set(metrics.budget)==set(FOUR) and len(metrics)==4
                checked[case]=len(local)
            else:
                metrics=accuracy[accuracy.bank.eq('fresh_simclr') & accuracy.method.eq(arm) & accuracy.condition.eq(case)]
                assert len(metrics)==18 and set(metrics[metrics.metric.eq('mlp')].budget)==set(FOUR)
                assert set(metrics[metrics.metric.eq('one_nn')].budget)==set(range(100,1401,100))
            for r in metrics.itertuples():
                assert r.annotation_sha256==pin and r.seed==0
                assert membership(rows[:r.budget],labels[:r.budget])==r.membership_key
    return checked,original_files


def report(verify=False):
    check()
    d=collect()
    if d.empty:return False
    reference=references()
    full=pd.concat([reference,d],ignore_index=True)
    g=full.pivot(index=KEY,columns='method',values='accuracy')
    pieces=[];labels={'archived_parent':['uherding'],'released_uherding':['released_uherding'],
                      'npc_original':['npc_original'],'weighted_npc_original':['weighted_npc_original'],
                      'maxherding':['maxherding'],'probcover':['probcover'],'strongest_three':list(CORE),
                      'strongest_eight_complete':list(PAPER),'replayed_parent':['uherding_replay'],
                      'strongest_acquisitions_and_readouts':[*PAPER,'matched_external_readouts'],
                      'ratio_margin':['ratio_margin']}
    for arm in ARMS:
        if arm not in g:continue
        for name,methods in labels.items():
            if arm in methods or not set(methods).issubset(g):continue
            v=g[[arm,*methods]].dropna()
            if not len(v):continue
            best=v[methods].max(axis=1)
            pieces.append(pd.DataFrame(dict(arm=arm,reference=name,accuracy=v[arm],
                reference_accuracy=best,winning_reference=v[methods].idxmax(axis=1),delta_pp=(v[arm]-best).round(6))).reset_index())
    if not pieces:return False
    pairs=pd.concat(pieces,ignore_index=True)
    for _,q in pairs[(pairs.budget==100)&pairs.reference.isin(['replayed_parent','archived_parent','ratio_margin'])].groupby('bank'):
        np.testing.assert_allclose(q.delta_pp,0,atol=1e-5)
    save('accuracy.csv',d);save('paired.csv',pairs)
    m=profiles()
    if len(m):save('mechanism.csv',m)
    replay=parent_replay()
    if len(replay):save('parent_replay.csv',replay)
    prof=[]
    for scope,data in [('four',pairs[pairs.budget.isin(FOUR)]),('all14',pairs)]:
        grouped=pd.concat([data.assign(regime=data.condition),data[data.condition.str.startswith('sym')].assign(regime='symmetric'),
                           data[data.condition.str.startswith('asym')].assign(regime='asymmetric')])
        s=grouped.groupby(['bank','arm','regime','reference','metric']).delta_pp.agg(
            n='size',wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=scope
        s['expected']=s.regime.isin(['symmetric','asymmetric']).map({True:4,False:1})*(4 if scope=='four' else 14)
        s['complete']=s.n.eq(s.expected)
        prof.append(s)
    summary=pd.concat(prof,ignore_index=True);save('summary.csv',summary)
    expected=(10*(14+4)*2)+((10+10+9)*14*2*3)
    numerical={}
    for bank in BANKS:
        block=d[d.bank.eq(bank)]
        numerical[bank]={metric:int(block.metric.eq(metric).sum()) for metric in ['one_nn','mlp']}
    if verify:
        assert len(d)==expected,(len(d),expected,numerical)
        expected_rounds=2*13*(10+10+10+9)
        assert len(m)==expected_rounds and m[m.arm.eq('projected_margin')].final_column_error.max()<=1e-7
        assert len(replay)==29 and replay.identity_weight_hashes.eq(13).all()
        for bank in BANKS[1:]:
            for case in (CASES[:-1] if bank=='imagenet50' else CASES):
                methods=['uherding_replay',*ARMS]
                query=d[d.bank.eq(bank)&d.condition.eq(case)&d.metric.eq('mlp')]
                for arm in methods:
                    with np.load(HERE/bank/'evaluation/orders'/case/(arm+'.npz')) as f:
                        ids,labels=f['rows'],f['known']
                    assert len(ids)==len(np.unique(ids))==len(labels)==1400
                    for r in query[query.method.eq(arm)].itertuples():
                        assert membership(ids[:r.budget],labels[:r.budget])==r.membership_key
        independently_replayed,original_files=verify_fresh(d)
        (HERE/'verification.json').write_text(json.dumps(dict(rows=len(d),rounds=len(m),counts=numerical,tests=check(),
            sealed_identical_full_orders=int(replay.ordered_positions_matching_archive.eq(1400).sum()),
            sealed_identical_final_sets=int(replay.common_final_members.eq(1400).sum()),
            existing_local_parent_replays=independently_replayed,
            fresh_temporary_parent_files_rechecked=original_files,
            fresh_archived_parent_membership_checks=len(FOUR)*len(independently_replayed),
            fresh_archived_parent_round_checks=13*len(independently_replayed)),indent=2)+'\n')
    render(summary,numerical,m,pairs)
    return len(d)==expected


def render(q,numerical,mech,pairs):
    lines=['# Uniform class-mass U-Herding','',
        'The calibrated acquisition classifier stays fixed within each batch. A single ratio adjustment or its converged KL projection changes the top-two probability margin used to weight targets. All scoring uses the unchanged classifier. The direct parent uses the fixed-bandwidth, full-pool implementation. The authors’ released adaptive implementation appears separately in the comparisons. [U-Herding paper](https://openreview.net/pdf/0b53a1002679bae2e0fe9413650fffef50d01b4d.pdf) · [Frozen method, formulas, and controls](PROTOCOL.md)','',
        'Scores below are strict wins / completed primary budget comparisons and mean native accuracy change in percentage points. Primary budgets are 100, 400, 800, 1,400. The first 100 labels must tie the raw U parent. The eight-reference column requires all eight actual scores in every included cell.','',
        '| Bank | Method | Regime | vs matched raw U | vs released U | vs Netta NPC | vs strongest three | vs strongest eight |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for bank in BANKS:
        for arm in ARMS:
            for reg in ('clean','symmetric','asymmetric','cifar100n'):
                if bank=='imagenet50' and reg=='cifar100n':continue
                row=q[q.bank.eq(bank)&q.arm.eq(arm)&q.regime.eq(reg)&q.metric.eq('mlp')&q.scope.eq('four')]
                if row.empty:continue
                vals=[]
                parent='archived_parent' if bank=='fresh_simclr' else 'replayed_parent'
                for ref in (parent,'released_uherding','npc_original','strongest_three','strongest_eight_complete'):
                    r=row[row.reference.eq(ref)]
                    if r.empty:vals.append('—')
                    else:
                        v=r.iloc[0];vals.append(f'{v.wins}/{v.n}, {v.mean_pp:+.2f}'+(' (partial)' if not v.complete else ''))
                lines.append('| '+bank+' | '+arm+' | '+reg+' | '+' | '.join(vals)+' |')
    lines+=['','Fresh CIFAR uses a separately reconstructed feature bank and an independent synthetic draw. Its parent comes from the separately reproduced CPU run. The matched parent on each sealed bank is the concurrently replayed full-pool U classifier. Published panels retain the archived raw U, MaxHerding, ProbCover, released U-Herding, TypiClust, calibrated ProbCover, Netta’s original NPC with its own classifier and weighted NPC. The paired file also gives archived raw U separately.','',
            '| Bank | Native scores | 1NN scores |','|---|---:|---:|']
    for b,r in numerical.items():lines.append(f'| {b} | {r["mlp"]} | {r["one_nn"]} |')
    lines+=['','For two images with cat/dog probabilities (0.8, 0.2) and (0.3, 0.7), raw U-Herding weights them 0.40 and 0.60. Their average cat probability is 55%. After projection the two diagonal probabilities are each 0.753, assigning each image an uncertainty weight of 0.493. The original kernel then decides which image adds more coverage.']
    lines+=['','[All checkpoints and individual references](paired.csv) · [Four- and fourteen-budget summaries](summary.csv) · [Same-history changes and class-mass residuals](mechanism.csv)']
    if (HERE/'parent_replay.csv').is_file():
        rep=pd.read_csv(HERE/'parent_replay.csv')
        lines+=['',f'The unchanged calibrated weight matched its original target vector in all {int(rep.identity_weight_hashes.sum())} replayed classifier rounds. {rep.ordered_positions_matching_archive.eq(1400).sum()}/{len(rep)} finished reference runs matched every archived position and {rep.common_final_members.eq(1400).sum()}/{len(rep)} matched the full set of 1,400 labeled images. [Parent replay receipts](parent_replay.csv)']
        audit_path=HERE/'simclr/audit/sym30.json'
        if audit_path.exists():
            audit=json.loads(audit_path.read_text())
            lines+=['',f'With the archived input set and saved classifier in each round, the additional reproduction on the original {audit["device"]} node matched {audit["ordered_replayed"]}/1,400 CIFAR SimCLR symmetric-30 positions. The replayed-parent column retains the concurrently computed comparison. [Original-node audit](simclr/audit/sym30.json)']
    analytic=HERE/'fresh_simclr/cold_mechanism.csv'
    if analytic.exists():
        diag=pd.read_csv(analytic);v=diag[(diag.arm=='projected_margin')&(diag.condition=='clean')].iloc[0]
        sym=diag[diag.condition.str.startswith('sym')].pivot(index='condition',columns='arm',values=['raw_accuracy','adjusted_accuracy'])
        gains=sym['adjusted_accuracy']['projected_margin']-sym['raw_accuracy']['projected_margin']
        lines+=['','## What changed at the first classifier fit','',
            f'After 100 clean labels, {int(v.seen_labels)} classes had appeared. On the other {int(v.unlabeled_rows):,} eligible training images, projected top-class accuracy rose from {v.raw_accuracy:.2f}% to {v.adjusted_accuracy:.2f}%. It changed {int(v.changed_top):,} winners, including {int(v.new_winner_unseen)} new predictions for never-labeled classes. Under symmetric noise the acquisition classifier’s change ranged from {gains.min():+.2f} to {gains.max():+.2f} pp. Single-step alignment achieved slightly higher accuracy at each symmetric rate. This post-hoc diagnostic uses clean training labels only after the acquisition trajectories were frozen. [Prediction and class-mass diagnostics](fresh_simclr/cold_mechanism.csv)']
    finished=q[q.complete&q.scope.eq('all14')&q.metric.eq('mlp')&q.regime.eq('clean')]
    if len(finished):
        lines+=['','## Clean data, all 14 budgets','','| Bank | Method | vs matched raw U | vs released U | vs Netta NPC | vs strongest eight |',
                '|---|---|---:|---:|---:|---:|']
        for bank in BANKS[1:]:
            for arm in ARMS:
                block=finished[finished.bank.eq(bank)&finished.arm.eq(arm)]
                if block.empty:continue
                scores=[]
                for ref in ['replayed_parent','released_uherding','npc_original','strongest_eight_complete']:
                    row=block[block.reference.eq(ref)]
                    scores.append('—' if row.empty else f'{row.iloc[0].wins}/14, {row.iloc[0].mean_pp:+.2f}')
                lines.append('| '+bank+' | '+arm+' | '+' | '.join(scores)+' |')
    if all(numerical[b]['mlp']==(80 if b=='fresh_simclr' else (9 if b=='imagenet50' else 10)*42) for b in BANKS):
        passed=[]
        decisions=[]
        for (bank,arm,case),cell in pairs[pairs.metric.eq('mlp')&pairs.budget.isin(FOUR)].groupby(['bank','arm','condition']):
            raw='archived_parent' if bank=='fresh_simclr' else 'replayed_parent'
            controls=cell[cell.reference.eq(raw)].set_index('budget').delta_pp
            external='strongest_three' if bank=='fresh_simclr' else 'strongest_eight_complete'
            comp=cell[cell.reference.eq(external)].delta_pp
            assert len(controls)==len(comp)==4 and controls.loc[100]==0
            gate=bool((controls.loc[[400,800,1400]]>0).all() and controls.mean()>=.5)
            full=q[q.bank.eq(bank)&q.arm.eq(arm)&q.metric.eq('mlp')&q.regime.eq(case)&q.scope.eq('all14')].set_index('reference')
            decision=dict(bank=bank,arm=arm,condition=case,parent=raw,external=external,
                          primary_parent_wins=int(controls.gt(0).sum()),primary_parent_mean_pp=controls.mean(),
                          primary_external_wins=int(comp.gt(0).sum()),primary_external_mean_pp=comp.mean(),passes_parent=gate)
            for key,source in [('parent',raw),('external',external)]:
                scores=full.loc[source]
                assert scores.n==(4 if bank=='fresh_simclr' else 14)
                decision[key+'_native_budgets']=int(scores.n)
                decision[key+'_all14_wins']=int(scores.wins) if scores.complete else None
                decision[key+'_all14_mean_pp']=scores.mean_pp if scores.complete else None
            decisions.append(decision)
            if gate:
                def complete_result(ref):
                    z=full.loc[ref]
                    return f'{z.wins}/14, {z.mean_pp:+.2f}' if z.complete else '—'
                passed.append(f'| {bank} | {arm} | {case} | {controls.mean():+.2f} | {int((comp>0).sum())}/{len(comp)}, {comp.mean():+.2f} | {complete_result(raw)} | {complete_result(external)} |')
        assert len(decisions)==78
        save('decisions.csv',pd.DataFrame(decisions))
        lines+=['','## Conditions meeting the direct-parent rule','',
            'All three informed checkpoints (400, 800, 1,400) must strictly improve, with a four-budget mean gain of at least +0.50 pp. The separate external comparison uses all eight references on sealed banks and three on the independent CIFAR draw.','',
            '| Bank | Method | Condition | vs parent, four budgets | vs external, four budgets | vs parent, 14 budgets | vs external, 14 budgets |','|---|---|---|---:|---:|---:|---:|',*passed]
        if not passed:lines+=['','No condition met the direct-parent threshold.']
        lines+=['','[All 78 decisions](decisions.csv) include the four-budget comparison for each method and setting. '
                'Fresh SimCLR has four native budgets and all 14 cosine 1NN budgets. Each original bank has all 14 budgets for both evaluators.']
        proof=HERE/'verification.json'
        if proof.exists():
            check=json.loads(proof.read_text())
            if check.get('fresh_archived_parent_membership_checks')==40 and not check.get('fresh_temporary_parent_files_rechecked'):
                lines+=['','The temporary fresh SimCLR orders expired. [Verification](verification.json) checked the original native fit hashes '
                        'for all 40 ordered row and label prefixes, the eligible-row checksum, and 130 saved acquisition rounds. '
                        'Both candidate histories were checked at every scored budget.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report('--verify' in sys.argv)
