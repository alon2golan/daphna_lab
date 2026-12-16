"""Compare label-free ball rules and refresh schedules on matched, frozen selections."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots
from vast_herding_dashboard_20261120 import direction_panel as ui, transfer_panel as study

KEY=ui.KEY
SETS={
    'pool_radius':('volume','neighbors','proxy'),
    'mix':('distance','consensus','rbf','average7','average3'),
    'discount_sweep':('half','double','close'),
    'immediate':('now1','now3'),
    'moved':('nowvalid','nowfine'),
    'density':('density3','density1'),
}
RULES={
    'now3':'Three radii · immediate',
    'now1':'Original radius · immediate',
    'nowvalid':'Validation radius · immediate',
    'nowfine':'Finer radius · immediate',
    'density3':'Three radii · relative occupancy',
    'density1':'Original radius · relative occupancy',
    'average3':'Three radii · batch',
    'half':'Three radii · half power',
    'double':'Three radii · double power',
    'close':'Three radii · close matches',
    'average7':'Seven radii · batch',
    'neighbors':'Closest 13 · batch',
    'volume':'Mean degree 13 · batch',
    'proxy':'Graph agreement · batch',
    'distance':'Agreement and distance · batch',
    'consensus':'Agreement and consensus · batch',
    'rbf':'Distance alone · batch',
}
SAME3={'now3','half','double','close'}
SHARED='Shared votes · unit weight'
SIMPLE='Ordinary coverage'
PREVIOUS='Shared votes · batch discount'
for label,color,shape in [(PREVIOUS,'#C15C04','square'),(SIMPLE,'#1A87AC','circle')]:
    plots.STYLES[label]=(color,'solid',shape)
for name in RULES.values():
    plots.STYLES[name]=('#007653','solid','diamond')

def read_data():
    base=study.read_scores()
    key=KEY+['seed','annotation_sha256']
    hist=pd.read_csv(study.ROOT/'direction_anchor_raw.csv')
    anchor=hist[hist.method.eq(ui.PRIMARY)]
    papers=pd.read_csv(study.ROOT/'direction_papers.csv')
    if len(papers)!=812 or len(papers.merge(anchor[key],on=key,validate='many_to_one'))!=812:
        raise ValueError('Unpaired published control')
    scores=base[KEY+['plain','fine_pc','maxherding','uherding','npc','published','best3','combined']]
    scores=scores.merge(papers.pivot(index=KEY,columns='method',values='one_nn'),
                        on=KEY,how='left',validate='one_to_one')
    pc=pd.read_csv(study.ROOT/'immediate_pc.csv')
    scores=scores.merge(pc,on=KEY,validate='one_to_one')
    if len(scores)!=980 or not scores.fixed_r.eq(scores.bank.map(study.FINE)*1000).all():
        raise ValueError('Unexpected ProbCover sweep')
    np.testing.assert_allclose(scores.fixed7,scores.fine_pc,atol=1e-6)
    if not scores.any7.between(scores.fixed7,100).all():
        raise ValueError('Inconsistent ProbCover ceiling')
    scores['originals']=scores[['best3','published','fixed7']].max(axis=1)
    scores['retro']=scores[['originals','any7']].max(axis=1)
    scores['extended']=scores[['combined','typiclust','pc_calibrated']].max(axis=1)
    full=[]
    for tag,options in SETS.items():
        lock=pd.read_csv(study.ROOT/('discount_lock.csv' if tag=='discount_sweep' else tag+'_lock.csv'))
        src=pd.read_csv(study.ROOT/f'{tag}_raw.csv')
        if (len(lock)!=15*len(options) or lock.duplicated(['bank','geometry','method']).any()
            or not lock.digest.str.fullmatch('[0-9a-f]{64}').all()
            or len(src)!=980*3*len(options) or src.duplicated(KEY+['geometry','method']).any()
            or set(src.geometry)!=set(options) or set(src.method)!={'binary','directed','scalar'}
            or not src.one_nn.between(0,100).all() or not src.seed.eq(0).all()
            or not src.membership_key.str.fullmatch('[0-9a-f]{64}').all()
            or not src.changed.between(0,src.budget).all()
            or len(src.merge(anchor[key],on=key,validate='many_to_one'))!=len(src)):
            raise ValueError('Unmatched radius observations in '+tag)
        ids=src[src.budget.eq(100)&src.method.ne('binary')]
        agree=ids.groupby(KEY+['geometry']).membership_key.nunique()
        if not agree.eq(2 if tag in ('immediate','moved','density') else 1).all():
            raise ValueError('Inconsistent first batch')
        wide=src.pivot(index=KEY+['geometry'],columns='method',values='one_nn').reset_index()
        if len(wide)!=980*len(options) or wide.isna().any().any():
            raise ValueError('Missing paired scores')
        r=lock[lock.method.eq('binary')][['bank','geometry','radius']]
        full.append(wide.merge(r,on=['bank','geometry'],validate='many_to_one'))
    data=pd.concat(full,ignore_index=True)
    if len(data)!=len(RULES)*980 or set(data.geometry)!=set(RULES):
        raise ValueError('Incomplete rules')
    q=data.merge(scores,on=KEY,validate='many_to_one')
    q['matched3']=q[['best3','binary']].max(axis=1,skipna=False)
    q['strong']=q[['extended','binary']].max(axis=1,skipna=False)
    # Timing and power checks must have the exact same kernel and coverage parents.
    q['previous']=np.nan
    for group,parent in [(SAME3,data[data.geometry.eq('average3')]),
                         ({'now1'},hist.pivot(index=KEY,columns='method',values='one_nn').reset_index()
                          .rename(columns={'pc':'binary',ui.PRIMARY:'scalar'}))]:
        mask=q.geometry.isin(group)
        old=parent.set_index(KEY).loc[pd.MultiIndex.from_frame(q.loc[mask,KEY])]
        np.testing.assert_allclose(q.loc[mask,['binary','directed']],old[['binary','directed']],atol=1e-6)
        q.loc[mask,'previous']=old.scalar.to_numpy()
    for rule,tag in [('nowvalid','direction_valid'),('nowfine','direction')]:
        matched=pd.read_csv(study.ROOT/f'{tag}_raw.csv')
        prev=matched.pivot(index=KEY,columns='method',values='one_nn')
        idx=q.geometry.eq(rule)
        parent=prev.loc[pd.MultiIndex.from_frame(q.loc[idx,KEY])]
        np.testing.assert_allclose(q.loc[idx,['binary','directed']],parent[['pc','directed']],atol=1e-6)
        q.loc[idx,'previous']=parent[ui.PRIMARY].to_numpy()
    q['immediate']=np.nan
    for suffix in ('1','3'):
        idx=q.geometry.eq('density'+suffix)
        immediate=q[q.geometry.eq('now'+suffix)].set_index(KEY)
        same=immediate.loc[pd.MultiIndex.from_frame(q.loc[idx,KEY])]
        np.testing.assert_allclose(q.loc[idx,['binary','directed']],same[['binary','directed']],atol=1e-6)
        q.loc[idx,'immediate']=same.scalar.to_numpy()
        q.loc[idx,'previous']=same.previous.to_numpy()
    return q

def label(t):
    g=t.geometry.iloc[0]
    if g in SAME3 or g in ('average3','density3'):return '0.825 / 0.850 / 0.875' if t.bank.iloc[0]=='imagenet50' else '0.600 / 0.625 / 0.650'
    if g=='average7':return '0.775 to 0.925' if t.bank.iloc[0]=='imagenet50' else '0.550 to 0.700'
    if g=='neighbors':return '13 neighbors'
    return f'{t.radius.iloc[0]:.4f}'

def row(t):
    top=t[t.budget.le(1400)]
    if len(t)!=20 or len(top)!=14:raise ValueError('Incomplete 1NN curve')
    def vs(r):return ui.record(top.scalar-top[r])
    return {'Radius':label(t),'Three references':vs('originals'),'With coverage parent':vs('matched3'),
            'Vs. unit weight':vs('directed'),'Vs. batch discount':vs('previous') if top.previous.notna().all() else '—',
            'Vs. immediate':vs('immediate') if top.immediate.notna().all() else '—',
            'Vs. NPC':vs('npc'),'Per-budget radius':vs('retro'),'Extended':vs('strong'),
            '100–2,000¹':ui.record(t.scalar-t.matched3)}

def rows(q,b,c,rule):
    case=q[q.condition.eq(c)]
    bank=case[case.bank.eq(b)]
    first=pd.DataFrame([{'Rule':name,**row(bank[bank.geometry.eq(g)])} for g,name in RULES.items()])
    arm=case[case.geometry.eq(rule)]
    second=pd.DataFrame([{'Dataset and features':study.NAMES[bb],**row(t)} for bb,t in arm.groupby('bank',sort=False)])
    return first,second

def curves_for(view,bank,arm,t):
    refs={**study.controls(bank),'npc':plots.HUMAN['npc']}
    if t.published.notna().any():refs['published']=plots.HUMAN['released_uherding']
    # A binary rule at the same radius is already a visible ProbCover curve.
    if t.radius.isna().all() or t.radius.iloc[0] not in [study.RADII[bank],study.FINE[bank]]:
        refs['binary']=SIMPLE
    refs['directed']=SHARED
    if t.previous.notna().all():refs['previous']=PREVIOUS
    ref=ui.reference(view,refs,'radius_rules')
    if arm.startswith('density'):
        refs['immediate']='Immediate · original discount'
        plots.STYLES[refs['immediate']]=('#902062','solid','square')
    names={**refs,'scalar':RULES[arm]}
    long=t.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
    if arm=='nowvalid':
        st.caption('Ordinary ProbCover selected this radius on a labeled validation set. Those labels cost extra.')
    if arm=='nowfine':
        st.caption('This sensitivity check uses the radius with the best mean clean test accuracy for ordinary ProbCover.')
    st.caption('Radius setting · '+label(t)+'. Ordinary coverage uses these same balls with no sharing. '
               'Unit weight isolates the effect of the discount. NPC filters labels with AUM. '
               'Reference curves stop at their last measured budget.')
    plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'radius_rule',cov.BUDGETS)

def panel(view,b,c,curves,card):
    rule=st.selectbox('Ball and weight rule',list(RULES),format_func=RULES.get,key='dir_ball_rule')
    q=read_data()
    t=q[q.bank.eq(b)&q.condition.eq(c)&q.geometry.eq(rule)].sort_values('budget')
    with curves:
        curves_for(view,b,rule,t)
    with card:
        first,second=rows(q,b,c,rule)
        st.subheader(RULES[rule]+' across feature banks',anchor=False)
        st.caption('Strict wins / budgets (mean gain in percentage points). All 14 budgets through 1,400 count, including ties. '
                   'Each synthetic condition uses one paired draw. Human labels use the fixed CIFAR-100N annotations.')
        st.dataframe(second,hide_index=True,width='stretch')
        st.subheader(study.NAMES[b]+' · all radius and weight rules',anchor=False)
        st.dataframe(first,hide_index=True,width='stretch')
        st.caption('Three references takes the strongest measured MaxHerding, U-Herding and fixed ProbCover per budget. '
                   'This includes released U-Herding on BYOL, SimCLR and ImageNet50. With coverage parent uses full-pool '
                   'U-Herding and adds the matching ball rule without sharing or discount. ¹Its full 20-budget comparison appears last. '
                   'Per-budget radius also lets ProbCover pick the best of seven radii at each test budget. This is a retrospective upper bound.')
        st.caption('Extended adds NPC and six Fermat variants, plus released U-Herding, TypiClust and calibrated ProbCover where available. '
                   'The seven-radius grids come from earlier work. The results are exploratory.')

def verification(q):
    intervals=pd.read_csv(study.ROOT/'immediate_intervals.csv')
    validation=pd.read_csv(study.ROOT/'immediate_val.csv')
    trials=q[q.geometry.isin(['now3','now1'])&q.budget.le(1400)].copy()
    paired=trials.merge(validation,on=KEY,validate='many_to_one',suffixes=('','_val'))
    if (len(validation)!=686 or len(paired)!=1372 or validation.isna().any().any()
        or len(intervals)!=72 or intervals.duplicated(['geometry','bank','condition','reference']).any()
        or not intervals.gain.between(intervals.lower,intervals.upper).all()):
        raise ValueError('Incomplete validation or paired intervals')
    for arm in ('now1','now3'):
        mask=paired.geometry.eq(arm)
        a=paired.loc[mask]
        paired.loc[mask,'val_parent']=a[['best3_val',arm+'_binary']].max(axis=1)
        paired.loc[mask,'val_rule']=a[arm+'_scalar']
    for key,t in intervals.groupby('reference'):
        label='matched3' if key=='matched' else key
        subset=trials[trials.condition.isin(['clean','cifar100n'])]
        k=['bank','condition','geometry']
        avg=subset.assign(delta=subset.scalar-subset[label]).groupby(k).delta.mean()
        np.testing.assert_allclose(t.set_index(k).gain.sort_index(),avg.sort_index(),atol=1e-6)
    return paired,intervals

def compare(t,delta_col,control):
    return ui.record(t[delta_col]-t[control])

def validation_table(pairs,limits,c):
    rows=[]
    for (bank,g),t in pairs[pairs.condition.eq(c)].groupby(['bank','geometry']):
        interval=limits[limits.bank.eq(bank)&limits.geometry.eq(g)&limits.condition.eq(c)&limits.reference.eq('matched')]
        ci='—'
        if len(interval):
            ci=f'[{interval.lower.item():+.2f}, {interval.upper.item():+.2f}]'
        rows.append({'Dataset and features':study.NAMES[bank],'Rule':RULES[g],
                     'Test 1NN':compare(t,'scalar','matched3'),'Paired 95% interval':ci,
                     'Validation 1NN':compare(t,'val_rule','val_parent'),
                     'Test vs. batch refresh':compare(t,'scalar','previous'),
                     'Test vs. unit weight':compare(t,'scalar','directed')})
    return pd.DataFrame(rows)

def checks(view,b,c,curves,card):
    q=read_data()
    pairs,limits=verification(q)
    rule=st.selectbox('Immediate rule',['now3','now1'],format_func=RULES.get,key='dir_immediate')
    options=['Test and validation','Noise replay','Smaller training pools']
    if c in ('clean','cifar100n'):options.append('MLP and 1NN')
    check=st.selectbox('Check',options,key='dir_which_check')
    if check=='Smaller training pools':return pool_view(view,b,c,rule,curves,card)
    if check=='MLP and 1NN':return head_view(view,b,c,rule,curves,card)
    if check=='Noise replay':return noise_view(q,view,b,c,rule,curves,card)
    t=pairs[pairs.bank.eq(b)&pairs.condition.eq(c)&pairs.geometry.eq(rule)].sort_values('budget')
    refs={'fine_pc':ui.pc_style(study.FINE[b]),'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding']}
    names={**refs,'scalar':RULES[rule]}
    with curves:
        ref=ui.reference(view,refs,'immediate')
        st.caption('Same selected images. The first chart uses the original clean test labels. The second uses '
                   'the clean validation split, which informed earlier radius sweeps.')
        cols=['budget',*names]
        test=t[cols].melt(id_vars='budget',var_name='method',value_name='test')
        val=t[['budget','fine_pc_val','maxherding_val','uherding_val','val_rule']].copy()
        val.columns=cols
        validation=val.melt(id_vars='budget',var_name='method',value_name='validation')
        both=test.merge(validation,on=['method','budget'],validate='one_to_one')
        plots.draw(both,names,{'Test · 1NN':'test','Validation · 1NN':'validation'},ref,'immediate_checks')
    with card:
        st.subheader('Which changes hold up?',anchor=False)
        st.caption('Strict wins / 14 budgets (mean gain in points). Compare to the strongest of MaxHerding, '
                   'full-pool U-Herding, fixed ProbCover settings and each rule’s ordinary coverage parent. '
                   'The last two columns isolate refresh timing and weighting.')
        st.dataframe(validation_table(pairs,limits,c),hide_index=True,width='stretch')
        st.caption('Intervals use 5,000 paired resamples of test images within class, keeping all budgets together and the '
                   'winning control fixed at each budget. Only clean data and CIFAR-100N have intervals. They measure test-image '
                   'variation and exclude uncertainty from choosing rules and radii.')

def replay(q):
    raw=pd.read_csv(study.ROOT/'fixed_noise_raw.csv')
    ana=pd.read_csv(study.ROOT/'fixed_noise.csv')
    markers=['maxherding','probcover','plain','fine_pc']
    if (len(raw)!=9*980 or raw.duplicated(KEY+['method']).any() or len(ana)!=2*980
        or ana.duplicated(KEY+['geometry']).any() or set(ana.geometry)!={'now1','now3'}
        or not raw.replicates.eq(np.where(raw.condition.str.startswith(('sym','asym')),200,1)).all()
        or not raw[['simulated','observed','expected']].apply(lambda x:x.between(0,100)).all().all()
        or not ana.win_all.between(0,ana.win_fixed).all() or not ana.win_fixed.between(0,1).all()):
        raise ValueError('Incomplete fixed-order replay')
    original=raw.pivot(index=KEY,columns='method',values='observed')
    pred=raw.pivot(index=KEY,columns='method',values='expected')
    if len(pred)!=980 or pred.isna().any().any():
        raise ValueError('Missing expected score')
    for method in ['now3','now1']:
        measured=q[q.geometry.eq(method)].set_index(KEY).sort_index()
        np.testing.assert_allclose(measured[['scalar','maxherding','plain','fine_pc']],
                                   original[[method,'maxherding','plain','fine_pc']],atol=1e-6)
        scored=ana[ana.geometry.eq(method)].set_index(KEY).sort_index()
        np.testing.assert_allclose(scored.expected,pred[method],atol=1e-6)
        np.testing.assert_allclose(scored.control,pred[markers].max(axis=1),atol=1e-6)
        np.testing.assert_allclose(scored.gain,scored.expected-scored.control,atol=1e-6)
    return raw,ana

def replay_table(ana,rule,c):
    result=[]
    t=ana[ana.budget.le(1400)&ana.geometry.eq(rule)&ana.condition.eq(c)]
    for b,part in t.groupby('bank'):
        repeated=part.reps.eq(200).all()
        result.append({'Dataset and features':study.NAMES[b],
            'Mean vs. strongest mean':ui.record(part.gain),
            'Simulation vs. same control':f'{part.mean_draw.mean():+.2f}' if repeated else '—',
            'Wins vs. same control':f'{part.win_fixed.mean():.1%}' if repeated else '—',
            'Wins vs. all on each draw':f'{part.win_all.mean():.1%}' if repeated else '—',
            'Gain vs. best on each draw':f'{part.draw_gain.mean():+.2f}' if repeated else '—'})
    return pd.DataFrame(result)

def noise_view(q,view,b,c,rule,curves,card):
    raw,data=replay(q)
    t=raw[raw.bank.eq(b)&raw.condition.eq(c)]
    refs={'maxherding':'MaxHerding','plain':ui.pc_style(study.RADII[b]),**ui.extra_pc(b)}
    if not np.allclose(t[t.method.eq('probcover')].sort_values('budget').expected,t[t.method.eq('plain')].sort_values('budget').expected):
        refs['probcover']='ProbCover · archive'
        plots.STYLES[refs['probcover']]=('#82551C','solid','square')
    refs['unit'+rule[-1]]=SHARED
    if rule=='now3':refs['mix']=SIMPLE
    names={**refs,rule:RULES[rule]}
    with curves:
        ref=ui.reference(view,refs,'immediate_noise')
        if c.startswith(('sym','asym')):
            metrics={'Expected accuracy · 1NN':'expected','Mean of 200 draws · 1NN':'simulated'}
            st.caption('Each selected set is frozen before annotation. The first chart uses the exact flip probabilities. '
                       'The second uses 200 fresh paired draws per noise level. U-Herding and NPC depend on observed labels '
                       'and need new selections for every draw, so this comparison excludes both.')
        else:
            st.caption('One observed label vector. Choose a symmetric or asymmetric condition to see the 200 fresh draws.')
            metrics={'Observed accuracy · 1NN':'observed'}
        plots.draw(t[t.method.isin(names)],names,metrics,ref,'immediate_noise',cov.BUDGETS)
    with card:
        st.subheader('Fixed selections · 100–1,400 labels',anchor=False)
        st.caption('At each budget, select the larger expected accuracy among MaxHerding and all fixed ProbCover controls. '
                   'Count strict wins and include ties in the mean. The last two columns instead choose the strongest '
                   'control after each random draw. Those comparisons give the controls an advantage.')
        st.dataframe(replay_table(data,rule,c),hide_index=True,width='stretch')
        st.subheader(study.NAMES[b]+' · noise levels',anchor=False)
        rows=[]
        for case in study.conditions(b):
            one=replay_table(data,rule,case)
            rec=one[one['Dataset and features'].eq(study.NAMES[b])].iloc[0].drop('Dataset and features')
            rows.append({'Labels':cov.ui.condition_name(case),**rec.to_dict()})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption('Only synthetic rows use simulations. Each draw shares one corrupted training vector between '
                   'all methods, budgets and encoders of the same dataset. The 14 budgets overlap.')

def small_pools():
    a=pd.read_csv(study.ROOT/'immediate_pool.csv')
    keys=KEY+['pool_seed']
    baseline=pd.read_csv(study.ROOT/'direction_pool_raw.csv')
    t=a.merge(baseline,on=keys,validate='one_to_one',suffixes=('','_historic'))
    if (len(a)!=3430 or len(t)!=3430 or set(t.pool_seed)!=set(range(101,106))
        or not a.groupby(KEY).size().eq(5).all() or not a.budget.isin(plots.HORIZON).all()
        or not a.drop(columns=keys).apply(lambda x:x.between(0,100)).all().all()):
        raise ValueError('Unmatched 80% pool runs')
    for m in ['anchor_pc','fine_pc','directed','directed_scalar']:
        np.testing.assert_allclose(t[m],t[m+'_historic'],atol=1e-6)
    return a

def small_table(pools,c):
    rows=[]
    for bank,t in pools[pools.condition.eq(c)].groupby('bank'):
        for rule in ('now3','now1'):
            labels=['anchor_pc','fine_pc']+(['binary3'] if rule=='now3' else [])
            d=(t[rule]-t[labels].max(axis=1)).round(6)
            by_pool=d.groupby(t.pool_seed).mean()
            unit,batch=('unit3','batch3') if rule=='now3' else ('directed','directed_scalar')
            rows.append({'Dataset and features':study.NAMES[bank],'Rule':RULES[rule],
                         'Vs. coverage controls':ui.record(d.groupby(t.budget).mean()),
                         'Positive pools':f'{by_pool.round(6).gt(0).sum()}/5',
                         'Smallest pool gain':f'{by_pool.min():+.2f}',
                         'Vs. unit weight':ui.record((t[rule]-t[unit]).groupby(t.budget).mean()),
                         'Vs. batch refresh':ui.record((t[rule]-t[batch]).groupby(t.budget).mean())})
    return pd.DataFrame(rows)

def pool_view(view,b,c,rule,curves,card):
    d=small_pools()
    t=d[d.bank.eq(b)&d.condition.eq(c)]
    unit,old=('unit3','batch3') if rule=='now3' else ('directed','directed_scalar')
    refs={'anchor_pc':ui.pc_style(study.RADII[b]),**ui.extra_pc(b),unit:SHARED,old:PREVIOUS}
    if rule=='now3':refs['binary3']=SIMPLE
    names={**refs,rule:RULES[rule]}
    with curves:
        ref=ui.reference(view,refs,'immediate_pool')
        st.caption('Mean accuracy over five overlapping 80% training subsets. Each run rebuilds the neighbor graph, '
                   'the graph coordinates and the entire selection order on that subset.')
        long=t.groupby('budget')[list(names)].mean().reset_index().melt(id_vars='budget',var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Smaller training pools · 1NN':'one_nn'},ref,'immediate_pool')
    with card:
        st.subheader('How often does the gain survive a new pool?',anchor=False)
        st.caption('For each pool and budget use the best of the original and finer ProbCover radii, plus ordinary '
                   'three-ball coverage for the three-radius rule. Average paired gains across pools before counting '
                   'wins out of 14. Positive pools counts positive means over budgets. These subsets overlap.')
        st.dataframe(small_table(d,c),hide_index=True,width='stretch')

def head_data():
    d=pd.read_csv(study.ROOT/'immediate_mlp.csv')
    if (len(d)!=1260 or not d.seed.eq(0).all() or not d.cpu_mlp.between(0,100).all()
        or not d.groupby(KEY).method.nunique().eq(10).all()
        or not d.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
        or not d.membership_key.str.fullmatch('[a-f0-9]{64}').all()):
        raise ValueError('Unpaired MLP measurements')
    check=KEY+['annotation_sha256','membership_key','seed']
    raw=pd.read_csv(study.ROOT/'immediate_raw.csv')
    for name,tag,m in [('now3','now3','scalar'),('now1','now1','scalar'),
                        ('mix_unit','now3','directed'),('mix_ball','now3','binary')]:
        v=d[d.method.eq(name)].merge(raw[raw.geometry.eq(tag)&raw.method.eq(m)],on=check,validate='one_to_one')
        if len(v)!=126:raise ValueError('Inconsistent MLP histories')
        np.testing.assert_allclose(v.one_nn_x,v.one_nn_y,atol=1e-6)
    old=pd.read_csv(study.ROOT/'direction_mlp.csv')
    overlap=d.merge(old,on=check+['method'],validate='one_to_one')
    if len(overlap)!=126*6:raise ValueError('Missing CPU reference')
    for name in ['cpu_mlp','one_nn']:
        np.testing.assert_allclose(overlap[name+'_x'],overlap[name+'_y'],atol=1e-6)
    return d

def head_table(d,c):
    rows=[]
    for bank,t in d[d.condition.eq(c)].groupby('bank'):
        for rule in ('now3','now1'):
            labels=['pc','fine_pc','maxherding','uherding']
            row={'Dataset and features':study.NAMES[bank],'Rule':RULES[rule]}
            for score,head in [('cpu_mlp','MLP'),('one_nn','1NN')]:
                a=t.pivot(index='budget',columns='method',values=score)
                if len(a)!=14 or a.isna().any().any():raise ValueError('Incomplete comparison')
                row[head+' vs. three']=ui.record(a[rule]-a[labels].max(axis=1))
                parents=labels+(['mix_ball'] if rule=='now3' else [])
                row[head+' with parent']=ui.record(a[rule]-a[parents].max(axis=1))
                row[head+' vs. unit']=ui.record(a[rule]-a['mix_unit' if rule=='now3' else 'directed'])
            rows.append(row)
    return pd.DataFrame(rows)

def head_view(view,b,c,rule,curves,card):
    d=head_data()
    t=d[d.bank.eq(b)&d.condition.eq(c)]
    unit='mix_unit' if rule=='now3' else 'directed'
    refs={'pc':ui.pc_style(study.RADII[b]),**ui.extra_pc(b),'maxherding':'MaxHerding',
          'uherding':plots.HUMAN['uherding'],unit:SHARED}
    if rule=='now3':refs['mix_ball']=SIMPLE
    else:refs['directed_scalar']=PREVIOUS
    names={**refs,rule:RULES[rule]}
    with curves:
        ref=ui.reference(view,refs,'immediate_mlp')
        st.caption('Identical selected images and labels. The first chart uses the original 300-epoch CPU training loop. '
                   'The second uses cosine 1NN. Clean data and the fixed CIFAR-100N labels only.')
        plots.draw(t[t.method.isin(names)],names,{'MLP':'cpu_mlp','Cosine 1NN':'one_nn'},ref,'immediate_mlp')
    with card:
        st.subheader('Does the result depend on the classifier?',anchor=False)
        st.caption('Strict wins and mean gain across 14 budgets. Three takes the strongest of MaxHerding, full-pool '
                   'U-Herding and both measured ProbCover radii. With parent adds the same ordinary coverage control. '
                   'Vs. unit isolates the discount on the same shared kernel.')
        st.dataframe(head_table(d,c),hide_index=True,width='stretch')
