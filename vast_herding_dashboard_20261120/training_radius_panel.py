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
}
RULES={
    'now3':'Three radii · immediate',
    'now1':'Original radius · immediate',
    'nowvalid':'Validation radius · immediate',
    'nowfine':'Finer radius · immediate',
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
        if not agree.eq(2 if tag in ('immediate','moved') else 1).all():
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
    return q

def label(t):
    g=t.geometry.iloc[0]
    if g in SAME3 or g=='average3':return '0.825 / 0.850 / 0.875' if t.bank.iloc[0]=='imagenet50' else '0.600 / 0.625 / 0.650'
    if g=='average7':return '0.775 to 0.925' if t.bank.iloc[0]=='imagenet50' else '0.550 to 0.700'
    if g=='neighbors':return '13 neighbors'
    return f'{t.radius.iloc[0]:.4f}'

def row(t):
    top=t[t.budget.le(1400)]
    if len(t)!=20 or len(top)!=14:raise ValueError('Incomplete 1NN curve')
    def vs(r):return ui.record(top.scalar-top[r])
    return {'Radius':label(t),'Three references':vs('originals'),'With coverage parent':vs('matched3'),
            'Vs. unit weight':vs('directed'),'Vs. batch discount':vs('previous') if top.previous.notna().all() else '—',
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
