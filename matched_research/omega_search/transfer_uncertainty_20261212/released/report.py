"""Audit live trajectories and pair their actual clean-test scores to the original control panel."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
BANKS=('imagenet50','byol','simclr')
ACTIVE=('transfer_tv','neighbor_conf','point_conf','paired_margin')
CORE=['maxherding','uherding','probcover']
PANEL=[*CORE,'released_uherding','pc_calibrated','typiclust','npc_original','weighted_npc_original']
KEY=['bank','condition','budget','seed','annotation_sha256','metric']
CHECK=[100,400,800,1400]
REGIMES={'clean':['clean'],'symmetric':[f'sym{x}' for x in (20,30,40,50)],'asymmetric':[f'asym{x}' for x in (20,30,40,50)],'human':['cifar100n']}


def membership(rows,known):
    h=hashlib.sha256()
    for v in (rows,known):
        a=np.ascontiguousarray(v,dtype=np.int64);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def load():
    base=pd.read_csv(ROOT.parents[1]/'graph_variance_weight_20261211/accuracy.csv')
    base=base[base.method.isin(PANEL)&base.bank.isin(BANKS)]
    assert not base.duplicated(KEY[:-1]+['method']).any() and base.seed.eq(0).all()
    published=base.melt(id_vars=KEY[:-1]+['method','membership_key'],value_vars=['mlp','one_nn'],var_name='metric',value_name='acc').dropna(subset=['acc'])
    measurements=[];proofs=[]
    for bank in BANKS:
        root=ROOT/bank
        for sub,metric in [('native','mlp'),('nearest','one_nn')]:
            for path in sorted((root/sub).glob('*.csv')):
                rows=pd.read_csv(path);m=rows.method.iat[0];condition=rows.condition.iat[0]
                assert rows.bank.eq(bank).all() and rows.method.eq(m).all() and m in ACTIVE and rows.condition.eq(condition).all()
                assert rows.seed.eq(0).all() and rows.test_count.eq(2500 if bank=='imagenet50' else 10000).all()
                assert rows[metric].between(0,100).all() and rows.budget.is_unique
                cert_path=root/'certificates'/f'{condition}_{m}.json'
                if not cert_path.exists():continue
                with np.load(root/'evaluation/orders'/condition/f'{m}.npz') as h:
                    order,ids,y=[h[k] for k in ('local','rows','known')]
                    assert len(y)==len(np.unique(ids))==len(np.unique(order))==1400
                with np.load(root/'cold.npz') as cold:np.testing.assert_array_equal(order[:100],cold['q'])
                for cell in rows.itertuples():assert cell.membership_key==membership(ids[:cell.budget],y[:cell.budget])
                cert=json.loads(cert_path.read_text())
                assert cert['local_order_sha256']==hashlib.sha256(order.tobytes()).hexdigest() and len(cert['rounds'])==14
                assert rows.annotation_sha256.eq(cert['annotation_sha256']).all()
                traces=cert['rounds'][1:]
                if m!='paired_margin':
                    assert all(t['posterior_rows']==(57847 if bank=='imagenet50' else 45000) and len(t['full_posterior_sha256'])==64 for t in traces)
                proofs.append(dict(bank=bank,condition=condition,method=m,metric=metric,checked_checkpoints=len(rows),
                    cold_equal=True,full_archived_parent_equal=cert['full_archived_order_equal'],fallbacks=sum(t.get('fallback',False) for t in traces),
                    archived_probe_reuse=sum(t['archived_classifier'] for t in traces),verified_on_trajectory_posteriors=13 if m!='paired_margin' else 0))
                rows=rows.rename(columns={metric:'acc'});rows['metric']=metric
                measurements.append(rows[KEY+['method','membership_key','acc']]);
    if proofs:pd.DataFrame(proofs).to_csv(ROOT/'order_checks.csv',index=False)
    if not measurements:return published,pd.DataFrame(columns=KEY+['method','membership_key','acc'])
    mine=pd.concat(measurements,ignore_index=True)
    assert not mine.duplicated(KEY+['method']).any()
    assert mine.groupby(KEY[:-1]+['method']).membership_key.nunique().eq(1).all()
    assert len(mine.merge(published[published.method.eq('released_uherding')][KEY],on=KEY,validate='many_to_one'))==len(mine)
    return published,mine


def pairs(cells):
    result=[]
    for m in ACTIVE:
        if m not in cells:continue
        references={**{r:[r] for r in PANEL},'best_three':CORE,'best_eight':PANEL}
        if m=='transfer_tv':references.update({r:[r] for r in ACTIVE[1:]})
        for name,refs in references.items():
            if any(r not in cells for r in refs):continue
            x=cells[[m,*refs]].dropna()
            if x.empty:continue
            strongest=x[refs].max(axis=1)
            result.append(pd.DataFrame(dict(candidate=m,reference=name,accuracy=x[m],reference_accuracy=strongest,
                strongest_id=x[refs].idxmax(axis=1),delta_pp=(x[m]-strongest).round(6))).reset_index())
    return pd.concat(result,ignore_index=True) if result else pd.DataFrame()


def mark(g,refs,budgets,nwins):
    required=list(refs)+['neighbor_conf','point_conf']
    selected=g[g.budget.isin(budgets)]
    scores=selected.groupby('reference').delta_pp.agg(count='count',wins=lambda s:int((s>0).sum()),mean='mean')
    if not all(r in scores.index and scores.loc[r,'count']==len(budgets) for r in required):return None
    return bool(all(scores.loc[r,'wins']>=nwins and scores.loc[r,'mean']>=.5 for r in refs)
                and all(scores.loc[r,'mean']>0 for r in ['neighbor_conf','point_conf']))


def tables(paired):
    summary=[];decisions=[]
    for bank in BANKS:
        for regime,conditions in REGIMES.items():
            if bank=='imagenet50' and regime=='human':continue
            subset=paired[(paired.bank==bank)&paired.condition.isin(conditions)]
            for scope,bs in [('four',CHECK),('after_cold',[400,800,1400]),('all',list(range(100,1401,100)))]:
                for (candidate,ref,metric),v in subset[subset.budget.isin(bs)].groupby(['candidate','reference','metric']):
                    summary.append(dict(bank=bank,regime=regime,scope=scope,candidate=candidate,reference=ref,metric=metric,
                        count=len(v),expected=len(bs)*len(conditions),wins=int(v.delta_pp.gt(0).sum()),ties=int(v.delta_pp.eq(0).sum()),mean_pp=v.delta_pp.mean()))
            for case in conditions:
                g=subset[(subset.condition==case)&subset.candidate.eq('transfer_tv')&subset.metric.eq('mlp')]
                decisions.append(dict(bank=bank,regime=regime,condition=case,shared_extension_gate=mark(g,['best_three'],CHECK,3),
                        full_external_and_matched_gate=mark(g,['paired_margin','best_eight'],[400,800,1400],2)))
    return pd.DataFrame(summary),pd.DataFrame(decisions)


def main():
    published,mine=load()
    jobs=[]
    for bank in BANKS:
        for file in sorted((ROOT/bank).glob('*.id')):
            job=file.read_text().strip()
            if job:jobs.append(dict(bank=bank,stage=file.stem,id=job))
    if jobs:pd.DataFrame(jobs).to_csv(ROOT/'jobs.csv',index=False)
    nmlp=int(mine.metric.eq('mlp').sum());nnn=int(mine.metric.eq('one_nn').sum())
    notes=['# Transfer uncertainty in released U-Herding','',
        'Each selected image can help its 13 closest raw-feature neighbors to the extent their current prediction is uncertain and their class probabilities agree with its own. The experiment substitutes this target weight inside the original released adaptive selector. The point and neighbor least-confidence arms and an unchanged released-margin rerun have their own independent acquisition trajectories. [Formulas, example and frozen decisions](PROTOCOL.md).','',
        f'Collected {nmlp} of 464 four-budget neural evaluation cells and {nnn} of 1,624 raw 1NN cells across the three original banks. A shared cold start makes 100-label candidate–parent comparisons exact ties when evaluated with the same classifier.']
    if not mine.empty:
        mine.sort_values(KEY+['method']).to_csv(ROOT/'accuracy.csv',index=False)
        combined=pd.concat([published,mine]).pivot(index=KEY,columns='method',values='acc')
        raw=pairs(combined);raw.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
        summary,decisions=tables(raw);summary.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f');decisions.to_csv(ROOT/'decisions.csv',index=False)
        notes+=['','Native four-budget evaluations. Each entry gives strict wins / comparison count and mean accuracy-point gain. A dash means that the relevant comparison has yet to cover the complete regime. The full reference panel requires all eight registered published methods in the same cell, including both original NPC classifiers.','','| Original bank | Condition | vs rerun U | vs best three | vs best eight | vs neighbor confidence | vs point confidence |','|---|---|---:|---:|---:|---:|---:|']
        cand=summary[(summary.candidate=='transfer_tv')&(summary.metric=='mlp')&(summary.scope=='four')]
        for (bank,regime),q in cand.groupby(['bank','regime'],sort=False):
            def detail(ref):
                s=q[q.reference==ref]
                if len(s)!=1 or s.iloc[0]['count']!=s.iloc[0].expected:return '—'
                v=s.iloc[0];return f"{int(v.wins)}/{int(v['count'])}, {v.mean_pp:+.2f}"
            notes.append('| '+' | '.join([bank,regime,*(detail(r) for r in ['paired_margin','best_three','best_eight','neighbor_conf','point_conf'])])+' |')
    notes+=['','[Scheduler receipts](jobs.csv) · [All present paired results](paired.csv) · [Results by regime](summary.csv) · [Prospective gate outcomes](decisions.csv).']
    (ROOT/'RESULTS.md').write_text('\n'.join(notes)+'\n');print(notes[4])


if __name__=='__main__':main()
