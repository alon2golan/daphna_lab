"""Recount every stored prediction and compare fixed-annotation matched controls."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scatter import ARMS,CORE,selfcheck
from bank_io import ROOT,P

BANKS=['fresh_simclr','simclr','byol','imagenet50','stl10_local','recovered_byol']
MASS=P/'class_mass_transport_20261212'
sys.path.insert(0,str(MASS))
sp=importlib.util.spec_from_file_location('published_panels',MASS/'report.py')
prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior)
PAIRED=['local','global','within_global','shuffled_local','simple','lda_ledoit_wolf','ridge_rda']
SCOPE={'screen':CORE,'all':tuple(range(100,1401,100))}


def save(name,d):
    f=ROOT/name;temp=f.with_suffix('.pending')
    d.to_csv(temp,index=False,float_format='%.6f');temp.replace(f)


def refs():
    orig=prior.references().query("metric=='mlp'")
    published={}
    for (b,c,n,pin),g in orig.groupby(['bank','condition','budget','annotation_sha256']):
        scores=g.set_index('method').accuracy.to_dict()
        pub=prior.CORE if b=='fresh_simclr' else prior.PAPER
        full=dict(scores)
        if all(m in scores for m in pub):
            name=max(pub,key=scores.get);full['strict_published']=scores[name];full['published_winner']=name
        published[b,c,n,pin]=full
    q=P/'prototype_prior_diffusion_20261212'
    a=pd.read_csv(q/'accuracy.csv').assign(bank='fresh_simclr')
    b=pd.read_csv(q/'original/accuracy.csv')
    for _,r in pd.concat([a,b],ignore_index=True).iterrows():
        key=r.bank,r.condition,int(r.budget),r.annotation_sha256
        s=published.setdefault(key,{})
        names=['diffusion','global','local','simple','uniform_prior','local_prior','global_prior','global_post_blend',
            'local_post_blend','pooled_count','half','prior_only','cs_matched','cs_published','global_cs_matched',
            'global_cs_published','local_cs_matched','local_cs_published','primary','post_blend','archived_external']
        options={m:float(r[m]) for m in names if m in r and pd.notna(r[m])}
        if options:
            s['previous_readouts']=max(options.values());s['previous_winner']=max(options,key=options.get)
    older_heads={'global','simple','one_nn_all','centered_angular','hu_pt_ncm','wu_weighted_knn','diffusion','npc_simple',
                'npc_retained_simple','weighted_npc_retained_simple','npc_one_nn_kept','weighted_npc_one_nn_kept',
                'npc_retained_1nn','weighted_npc_retained_1nn','weighted_npc_simple'}
    for source in ['prototype_asymmetric_20261211/paired.csv','prototype_maxherding_20261211/paired.csv',
                   'prototype_maxherding_20261211/confirmation/paired.csv']:
        z=pd.read_csv(P/source)
        if 'sample' in z:z=z[z['sample'].eq('official_test')]
        z=z[z.bank.isin(['simclr','byol','imagenet50'])&z.reference.isin(older_heads|set(prior.PAPER)|{'typiclust_original'})]
        for row in z.itertuples():
            k=row.bank,row.condition,row.budget,row.annotation_sha256
            v=published.setdefault(k,{})
            name='typiclust' if row.reference=='typiclust_original' else row.reference
            if name in prior.PAPER:v[name]=max(v.get(name,-np.inf),row.reference_accuracy)
            elif row.reference_accuracy>v.get('previous_readouts',-np.inf):
                v['previous_readouts']=row.reference_accuracy;v['previous_winner']=name
    for (bank,case,b,pin),v in published.items():
        paper=prior.CORE if bank=='fresh_simclr' else prior.PAPER
        if all(m in v for m in paper):
            n=max(paper,key=v.get);v.update(strict_published=v[n],published_winner=n)
    stl=P/'graph_variance_weight_20261211/portable_stl'
    raw=pd.concat([pd.read_csv(stl/'native.csv'),pd.read_csv(stl/'u_native.csv')],ignore_index=True)
    for (case,b,pin),group in raw[raw.method.isin(prior.CORE)].groupby(['condition','budget','annotation_sha256']):
        vals=group.set_index('method').accuracy.to_dict()
        if len(vals)==3:
            name=max(vals,key=vals.get)
            published['stl10_local',case,int(b),pin]=dict(**vals,strict_published=vals[name],published_winner=name)
    recovered=P/'local_bank_recovery_20261212/byol_references/cells'
    tables=[pd.read_csv(f) for f in recovered.glob('*.csv')]
    if tables:
        raw=pd.concat(tables,ignore_index=True)
        raw=raw[raw.metric.eq('mlp') & raw.method.isin(prior.CORE)]
        for (case,b,pin),g in raw.groupby(['condition','budget','annotation_sha256']):
            v=g.set_index('method').accuracy.to_dict()
            sc=published.setdefault(('recovered_byol',case,int(b),pin),{})
            sc.update(v)
            if all(m in v for m in prior.CORE):
                name=max(prior.CORE,key=v.get);sc.update(strict_published=v[name],published_winner=name)
    for bank in ['stl10_local','fresh_simclr','recovered_byol']:
        file=ROOT/bank/'diffusion_checks.csv'
        if not file.exists():continue
        for row in pd.read_csv(file).itertuples():
            panel=published.setdefault((bank,row.condition,row.budget,row.annotation_sha256),{})
            panel['same_label_diffusion']=row.accuracy
            panel['diffusion_membership']=row.membership_key
            if 'previous_readouts' not in panel or row.accuracy>panel['previous_readouts']:
                panel['previous_readouts']=row.accuracy;panel['previous_winner']='same_label_iscen_diffusion'
    return published


def group_cases(d):
    return pd.concat([d.assign(regime=d.condition),d[d.condition.str.startswith('sym')].assign(regime='symmetric'),
                      d[d.condition.str.startswith('asym')].assign(regime='asymmetric')],ignore_index=True)


def report():
    if not selfcheck():raise ValueError('Failed covariance checks')
    inherited=refs();records=[];comparisons=[];cells=[];all_preds={};actual=[]
    for bank in BANKS:
        folder=ROOT/bank
        truthpath=folder/'test_truth.npy'
        if not truthpath.is_file():continue
        y=np.load(truthpath)
        for f in [*(folder/'cells').glob('*.json'),*(folder/'replication').glob('*/cells/*.json')]:
            a=json.loads(f.read_text());case=a['condition'];b=a['budget'];draw=a['draw'];pin=a['annotation_sha256']
            assert a['bank']==bank and len(y)==a['test_count'] and len(a['membership_key'])==64
            common=dict(bank=bank,condition=case,budget=b,draw=draw,seed=0,annotation_sha256=pin,
                        membership_key=a['membership_key'],test_count=len(y))
            with np.load(f.with_suffix('.npz')) as bundle:
                assert set(bundle)==set(ARMS)
                hits={m:bundle[m].astype(int)==y for m in ARMS}
            scores={}
            for m,h in hits.items():
                s=float(100*np.mean(h));np.testing.assert_allclose(s,a['accuracy'][m],atol=1e-8,rtol=0)
                scores[m]=s;records.append(dict(**common,method=m,accuracy=s))
            actual.append((bank,draw,case,b))
            for ref in PAIRED:
                comparisons.append(dict(**common,reference=ref,reference_winner=ref,accuracy=scores['within_local'],
                                       reference_accuracy=scores[ref],delta_pp=round(scores['within_local']-scores[ref],6)))
            candidates={'within_local':scores['within_local']}
            h=inherited.get((bank,case,b,pin),{})
            if 'same_label_diffusion' in h:
                assert h['diffusion_membership']==a['membership_key']
                comparisons.append(dict(**common,reference='same_label_diffusion',reference_winner='same_label_iscen_diffusion',
                    accuracy=scores['within_local'],reference_accuracy=h['same_label_diffusion'],delta_pp=round(scores['within_local']-h['same_label_diffusion'],6)))
            for name,ref in [('strict_published','published_winner'),('previous_readouts','previous_winner')]:
                if name in h:
                    comparisons.append(dict(**common,reference=name,reference_winner=h[ref],accuracy=scores['within_local'],
                              reference_accuracy=h[name],delta_pp=round(scores['within_local']-h[name],6)))
            if 'strict_published' in h and 'previous_readouts' in h:
                available={m:scores[m] for m in ['simple','lda_ledoit_wolf','ridge_rda','local','global']}
                available['previous/'+h['previous_winner']]=h['previous_readouts']
                available['published/'+h['published_winner']]=h['strict_published']
                winner=max(available,key=available.get)
                comparisons.append(dict(**common,reference='strongest_combined',reference_winner=winner,accuracy=scores['within_local'],
                    reference_accuracy=available[winner],delta_pp=round(scores['within_local']-available[winner],6)))
            all_preds[bank,draw,case,b]={m:(hits['within_local'].astype(np.int8)-hits[m]) for m in PAIRED}
            cells.append(dict(**common,dimension=a['dimension'],df=a['nu'],fraction_of_observed_scatter=a['fraction_observed'],
                  predictions_changed=a['mechanism']['within_local']['predictions_changed_vs_parent'],
                  parent_replay_json=json.dumps(a['local_global_replay_differences'])))
    if not records:return
    data=pd.DataFrame(records);pair=pd.DataFrame(comparisons);assert not data.duplicated(['bank','draw','condition','budget','method']).any()
    save('accuracy.csv',data);save('paired.csv',pair);save('mechanism.csv',pd.DataFrame(cells))
    summary=[];interval=[]
    for scope,bs in SCOPE.items():
        g=group_cases(pair[pair.budget.isin(bs)])
        s=g.groupby(['bank','draw','regime','reference']).delta_pp.agg(cells='size',wins=lambda a:a.gt(0).sum(),
              ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
        s['scope']=scope;s['expected']=np.where(s.regime.isin(['symmetric','asymmetric']),4,1)*len(bs)
        s['complete']=s.cells.eq(s.expected);summary.append(s)
        for (bank,draw,regime,ref),bdata in g[g.reference.isin(PAIRED)].groupby(['bank','draw','regime','reference']):
            if regime not in ['clean','symmetric','asymmetric','cifar100n']:continue
            y=np.load(ROOT/bank/'test_truth.npy');v=np.mean([all_preds[bank,draw,r.condition,r.budget][ref] for r in bdata.itertuples()],axis=0)
            m=v.mean();se=np.sqrt(sum((n/len(y))**2*np.var(v[y==c],ddof=1)/n for c,n in zip(*np.unique(y,return_counts=True))))
            interval.append(dict(bank=bank,draw=draw,regime=regime,scope=scope,reference=ref,cells=len(bdata),
                   mean_pp=100*m,lo95_pp=100*(m-1.959964*se),hi95_pp=100*(m+1.959964*se),test_count=len(y)))
    summary=pd.concat(summary,ignore_index=True);save('summary.csv',summary);save('intervals.csv',pd.DataFrame(interval))
    gate=[]
    for (bank,draw,regime),g in summary[summary.scope.eq('screen')&summary.complete].groupby(['bank','draw','regime']):
        vals=g.set_index('reference');pa=vals.loc['local'];sh=vals.loc['shuffled_local']
        direct=pa.wins>pa.cells/2 and pa.mean_pp>=.5 and sh.mean_pp>0
        e=vals.loc['strongest_combined'] if 'strongest_combined' in vals.index else None
        gate.append(dict(bank=bank,draw=draw,regime=regime,local_wins=pa.wins,parent_mean_pp=pa.mean_pp,
            shuffled_mean_pp=sh.mean_pp,direct_gate=bool(direct),strong_panel_available=e is not None,
            strong_panel_wins=None if e is None else int(e.wins),strong_panel_mean_pp=None if e is None else e.mean_pp,
            external_gate=False if e is None else bool(e.wins>e.cells/2 and e.mean_pp>=.5)))
    gate=pd.DataFrame(gate)
    if len(gate):save('gates.csv',gate)
    lines=['# Supervised covariance for the 13-neighbor prototype classifier','',
      'On identical MaxHerding labels, the classifier combines the eligible-neighbor covariance with label-conditioned within-class scatter. The prior contributes one observation per feature dimension, and the observed labels contribute one per within-class degree of freedom. Cosine prototypes and the inverse fourth root stay fixed. [Step-by-step method and two-coordinate example](METHOD.md) · [Frozen design and references](PROTOCOL.md)','',
      '| Dataset/features | Draw | Regime | vs original local head | vs shuffled scatter | vs supervised global | vs Ledoit–Wolf LDA | vs strongest earlier panel |',
      '|---|---:|---|---:|---:|---:|---:|---:|']
    grouped=summary[(summary.scope=='screen')&summary.regime.isin(['clean','symmetric','asymmetric','cifar100n'])]
    for (bank,draw,regime),v in grouped.groupby(['bank','draw','regime']):
        def fmt(ref):
            q=v[v.reference.eq(ref)]
            if not len(q):return '—'
            g=q.iloc[0];return f'{g.wins}/{g.cells}, {g.mean_pp:+.2f}'
        lines+=['| '+' | '.join([bank,str(draw),regime,*[fmt(k) for k in ['local','shuffled_local','within_global','lda_ledoit_wolf','strongest_combined']]])+' |']
    lines+=['','Wins / available primary budget cells and mean gain in percentage points. Primary budgets are 100, 400, 800 and 1,400. The strongest panel is formed per cell using matching published acquisitions, available earlier diffusion/C&S/prototype readouts, and same-label analytic classifiers. Replication draws use the exact archived full annotation-vector hashes. Sealed and reconstructed SimCLR share eligible images.']
    lines+=['','## Clean cross-dataset comparison at all 14 budgets','',
        'The published panel requires all eight archived pipeline scores on the sealed banks. Original Correct & Smooth and prior-blend readouts cover the four primary sealed budgets. The comparison at intervening budgets uses the strongest available independently scored readouts. On the additional reconstructions native paper references are available only at the four primary budgets.','',
        '| Bank | vs original local | vs shuffled labels | vs supervised global | vs published panel | vs combined panel |','|---|---:|---:|---:|---:|---:|']
    for bank in BANKS:
        v=summary[(summary.bank==bank)&summary.regime.eq('clean')&summary.scope.eq('all')&summary.complete]
        if v.empty:continue
        def cell(k):
            g=v[v.reference.eq(k)]
            if g.empty:return '—'
            a=g.iloc[0];return f'{a.wins}/{a.cells}, {a.mean_pp:+.2f}'
        lines.append('| '+' | '.join([bank,*[cell(ref) for ref in ['local','shuffled_local','within_global','strict_published','strongest_combined']]])+' |')
    lines+=['','## Clean CIFAR-100 SimCLR at every budget','',
        '| Comparison | Wins | Mean gain | Paired test-image 95% interval |','|---|---:|---:|---:|']
    for ref in [*PAIRED,'previous_readouts']:
        sub=summary[(summary.bank=='fresh_simclr')&(summary.regime=='clean')&(summary.scope=='all')&(summary.reference==ref)&summary.complete]
        if len(sub):
            v=sub.iloc[0]
            it=[r for r in interval if r['bank']=='fresh_simclr' and r['regime']=='clean' and r['scope']=='all' and r['reference']==ref]
            ci=f"[{it[0]['lo95_pp']:+.2f}, {it[0]['hi95_pp']:+.2f}]" if it else '—'
            lines.append(f'| {ref} | {v.wins}/{v.cells} | {v.mean_pp:+.2f} | {ci} |')
    lines+=['',f'{len(actual)} supervised condition–budget cells, each with eight independently recounted prediction vectors. [All method accuracies](accuracy.csv) · [Strict pairings](paired.csv) · [Paired fixed-history, test-image 95% intervals](intervals.csv)']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    numeric=dict(cells=len(actual),verified_prediction_vectors=len(records),by_bank=data.groupby('bank').size().to_dict())
    local_primary=sum(bank=='fresh_simclr' and b in CORE for bank,_,_,b in actual)
    sealed_primary=sum(bank in ['simclr','byol','imagenet50'] and b in CORE for bank,_,_,b in actual)
    if local_primary>=72 and sealed_primary>=116:
        (ROOT/'primary_verification.json').write_text(json.dumps(numeric,indent=2)+'\n')
    # Each received confirmation draw is four rates at four budgets, in addition to the
    # full registered primary and follow-up; bank expansions have predeclared fixed cell counts.
    expected={'fresh_simclr':172,'stl10_local':126,'recovered_byol':28,'simclr':172,'byol':172,'imagenet50':36}
    image_config=ROOT/'IMAGE_EXTENSION'
    if image_config.exists():expected['imagenet50']=int(image_config.read_text())
    actual_count={b:sum(k[0]==b for k in actual) for b in expected}
    numeric['expected_cells_by_bank']=expected;numeric['completed_cells_by_bank']=actual_count
    (ROOT/'completion.json').write_text(json.dumps(numeric,indent=2)+'\n')
    if actual_count==expected:
        (ROOT/'verification.json').write_text(json.dumps(numeric,indent=2)+'\n')
    print(numeric,flush=True)


if __name__=='__main__':report()
