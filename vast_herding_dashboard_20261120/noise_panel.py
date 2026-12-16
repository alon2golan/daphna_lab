"""One acquisition change per row. All noisy annotations stay in the 1NN classifier."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

ARMS={'disagreement':'Closer · disagreement','reliability':'Closer · reliability',
      'smooth':'Closer · smoothed votes','floor':'Closer · expanded ball','peers':'Closer · 13 peers only',
      'gap_divide':'Closer · divide by gap','gap_multiply':'Closer · multiply by gap'}
GAUSSIAN={'mh_disagreement':'MaxHerding · disagreement','normalized':'MaxHerding · inverse gap',
          'relative_votes':'MaxHerding · relative votes'}
MAIN=['byol','simclr','imagenet50']
for label,color,symbol in zip([*ARMS.values(),*GAUSSIAN.values()],
                              ['#006B52','#C33250','#206EC3','#B36700','#694493',
                               '#914444','#218585','#A44A15','#226FAF','#7C3FAB'],
                              ['diamond','square','triangle-up','star','cross']*2):
    plots.STYLES[label]=(color,'solid',symbol)
KEY=['bank','condition','budget']


def read(maximum=False):
    f=study.read_scores()
    if maximum:
        f=f[f.bank.isin(MAIN)]
        df=pd.read_csv(study.ROOT/'relative_grid.csv')
        if len(f)!=580:
            raise ValueError('Expected three Gaussian feature banks')
    else:
        df=pd.read_csv(study.ROOT/'noise_comparison.csv')
        if not df.radius.eq(df.bank.map(study.FINE)).all():
            raise ValueError('Unpaired ProbCover radius')
    arms=GAUSSIAN if maximum else ARMS
    if (len(df)!=len(arms)*len(f) or set(df.method)!=set(arms) or not df.seed.eq(0).all()
        or not df.one_nn.between(0,100).all()
        or not df.changed.between(0,df.budget-100).all()
        or not df.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        or not df.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Incomplete closer-vote comparison')
    first=df[df.budget.eq(100)]
    if not first.groupby(KEY).membership_key.nunique().eq(1).all():
        raise ValueError('Initial labels differ')
    wide=df.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    t=f.merge(wide,on=KEY,validate='one_to_one')
    if len(t)!=len(f) or t[list(arms)].isna().any().any():
        raise ValueError('Unmatched noise draws')
    first=t[t.budget.eq(100)]
    for m in arms:
        np.testing.assert_allclose(first[m],first.maxherding if maximum else first.fine_pc,atol=1e-6)
    return t,df


def comparison(t,m,label):
    row={'Selection':label}
    parent='maxherding' if m in GAUSSIAN else 'fine_pc'
    direct='mh_disagreement' if m in GAUSSIAN else 'disagreement'
    for r,k in [(parent,'Matched parent'),('best3','Best of three'),('npc','NPC'),
                ('all','With NPC and released U¹'),('combined','Also with Fermat'),
                (direct,'vs. disagreement')]:
        row[k]=study.result(t[m]-t[r]) if m!=r else '—'
    return row


def breakdown(t,method):
    rows=[]
    for b,name in study.NAMES.items():
        part=t[t.bank.eq(b)&t.budget.isin(plots.HORIZON)]
        if part.empty:continue
        for key,label in [('clean','Clean'),('sym','Symmetric 20–50%'),('asym','Asymmetric 20–50%'),
                          ('cifar100n','CIFAR-100N · human')]:
            g=part[part.condition.str.startswith(key)]
            if b=='imagenet50' and key=='cifar100n':
                continue
            assert len(g)==(56 if key in ('sym','asym') else 14)
            row={'Bank':name,'Labels':label}
            parent=('maxherding','MaxHerding') if method in GAUSSIAN else ('fine_pc','ProbCover')
            for r,k in [parent,('best3','Best of three'),('npc','NPC'),('combined','All controls')]:
                d=(g[method]-g[r]).round(6)
                assert d.notna().all()
                row[k]=f'{d.gt(0).sum()}/{len(d)} ({d.mean():+.2f})'
            rows.append(row)
    return pd.DataFrame(rows)


def cpu_data():
    f,raw=read()
    x=pd.read_csv(study.ROOT/'noise_mlp.csv')
    names={'fine_pc','uherding','maxherding','disagreement','smooth'}
    if (len(x)!=210 or x.duplicated(KEY+['method']).any() or set(x.method)!=names
        or not x.groupby(KEY).method.nunique().eq(5).all() or not x.budget.isin([400,800,1400]).all()
        or not x.seed.eq(0).all() or not x.cpu_mlp.between(0,100).all()
        or not x.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Expected all 210 paired CPU fits')
    idx=KEY+['method']
    q=f[f.budget.isin([400,800,1400]) & f.condition.isin(['sym20','sym50','cifar100n'])]
    grid=q.melt(id_vars=KEY,value_vars=sorted(names),var_name='method',value_name='original')
    z=x.merge(grid,on=idx,validate='one_to_one')
    if len(z)!=len(grid) or len(z)!=len(x):
        raise ValueError('Unpaired MLP condition')
    np.testing.assert_allclose(z.original,z.one_nn,atol=1e-5)
    matched=x.merge(raw,on=idx+['seed','annotation_sha256','membership_key'],validate='one_to_one')
    if len(matched)!=84:raise ValueError('Unexpected CPU acquisition history')
    return x


def cpu_card(data):
    rows=[]
    for metric,label in [('cpu_mlp','MLP'),('one_nn','Cosine 1NN')]:
        f=data.pivot(index=KEY,columns='method',values=metric)
        for c,g in f.groupby(level='condition'):
            for m in ('disagreement','smooth'):
                d=g[m]-g[['maxherding','uherding','fine_pc']].max(axis=1,skipna=False)
                row={'Condition':cov.ui.condition_name(c),'Classifier':label,'Selection':ARMS[m],
                     'Wins':f'{d.round(6).gt(0).sum()}/{len(g)}','Mean gain (pp)':round(d.mean(),2)}
                rows.append(row)
    return pd.DataFrame(rows)


FRESH={m:n for m,n in {**GAUSSIAN,**ARMS}.items() if m in
       ('relative_votes','mh_disagreement','smooth','disagreement')}


def repeat_data():
    t=pd.read_csv(study.ROOT/'gap_repeat.csv')
    cases=['sym20','sym30','sym40','sym50']
    expected={(b,c,draw,n) for b in MAIN for c in cases
              for draw in [2026121601,2026121602,2026121603] for n in cov.BUDGETS}
    expected.update({(b,'cifar100n',0,n) for b in ['byol','simclr'] for n in cov.BUDGETS})
    values=['fine_pc','probcover','plain','maxherding',*FRESH]
    if (len(t)!=760 or set(zip(t.bank,t.condition,t.draw,t.budget))!=expected
        or not t[values].apply(lambda a:a.between(0,100)).all().all()):
        raise ValueError('Expected three fresh annotation vectors at each synthetic rate')
    np.testing.assert_allclose(t.strongest,t[['maxherding','fine_pc','plain','probcover']].max(axis=1),atol=1e-5)
    first=t[t.budget.eq(100)]
    for m in FRESH:
        np.testing.assert_allclose(first[m],first.maxherding if m in GAUSSIAN else first.fine_pc,atol=1e-5)
    return t


def repeat_summary(t,rules):
    lines=[]
    for (b,c),g in t[t.budget.isin(plots.HORIZON)].groupby(['bank','condition']):
        for m in rules:
            base='maxherding' if m in GAUSSIAN else 'fine_pc'
            matched='mh_disagreement' if m in GAUSSIAN else 'disagreement'
            row={'Bank':study.NAMES[b],'Labels':cov.ui.condition_name(c),'Selection':FRESH[m]}
            for key,r in [('vs. parent',base),('vs. disagreement',matched),('Best parent per draw','strongest')]:
                d=g[m]-g[r]
                row[key]=study.result(d.groupby(g.budget).mean()) if m!=r else '—'
            d=(g[m]-g.strongest).groupby(g.draw).mean()
            row['Range by draw (pp)']=f'{d.min():+.2f} to {d.max():+.2f}' if len(d)>1 else 'Fixed'
            lines.append(row)
    return pd.DataFrame(lines)


def repeat_page(view):
    t=repeat_data()
    l,r=st.columns([1.3,1])
    b=cov.BANKS[l.selectbox('Dataset and feature bank',[k for k,v in cov.BANKS.items() if v in MAIN],key='repeat_cova_bank')]
    cases=['sym20','sym30','sym40','sym50']+([] if b=='imagenet50' else ['cifar100n'])
    c=r.selectbox('Noise condition',cases,format_func=cov.ui.condition_name,key='repeat_cova_case')
    part=t[t.bank.eq(b)&t.condition.eq(c)]
    refs={'maxherding':'MaxHerding','fine_pc':f'ProbCover · {study.FINE[b]:.3f}'}
    plots.STYLES[refs['fine_pc']]=plots.STYLES['ProbCover']
    names={**refs,**FRESH}
    ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='repeat_cova_ref') if view=='Accuracy vs. reference' else None
    st.caption('Fresh symmetric noise at 20–50% uses three new label draws and the original split. '
               'CIFAR-100N uses one fixed human vector. The plots use cosine 1NN. '
               'U-Herding and NPC have no matched acquisitions on these new draws.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        avg=part.groupby('budget')[list(names)].mean().reset_index()
        lines=avg.melt(id_vars='budget',var_name='method',value_name='one_nn')
        plots.draw(lines,names,{'Cosine 1NN':'one_nn'},ref,'repeat_cova',cov.BUDGETS)
    with card:
        st.caption('Strict wins out of 14 budgets and mean gain in percentage points. '
                   'Best parent takes the strongest MaxHerding or ProbCover score across the fixed radii '
                   'within each draw and budget. Average paired gains over draws before counting wins. '
                   'The last column gives the range of mean gains over that best parent.')
        st.dataframe(repeat_summary(part,FRESH),hide_index=True,width='stretch')
        m=st.selectbox('Compare one rule across all settings',list(FRESH),format_func=FRESH.get,key='repeat_cova_rule')
        st.dataframe(repeat_summary(t,[m]),hide_index=True,width='stretch')


def page(view):
    trial=st.query_params.get('study') in ('closer-pairs','repeat-discount')
    family=st.segmented_control('Comparison',['ProbCover','MaxHerding','MLP check','Fresh draws','Repeated pairs'],
                                default='Repeated pairs' if trial else 'ProbCover',key='noisec_family') or 'ProbCover'
    if family=='Repeated pairs':
        from vast_herding_dashboard_20261120 import conflict_panel
        conflict_panel.page(view)
        return
    if family=='Fresh draws':
        repeat_page(view)
        return
    maximum=family=='MaxHerding'
    cpu=family=='MLP check'
    left,right=st.columns([1.25,1])
    banks=[k for k,v in cov.BANKS.items() if not maximum or v in MAIN]
    label=left.selectbox('Dataset and feature bank',banks,key='noisec_bank')
    b=cov.BANKS[label]
    cases=study.conditions(b)
    if cpu:cases=[v for v in cases if v in ('sym20','sym50','cifar100n')]
    c=right.selectbox('Noise condition',cases,format_func=cov.ui.condition_name,key='noisec_case')
    refs={'fine_pc':f'ProbCover · {study.FINE[b]:.3f}','maxherding':'MaxHerding',
          'uherding':plots.HUMAN['uherding']}
    if maximum:refs={'maxherding':'MaxHerding',**refs}
    plots.STYLES[refs['fine_pc']]=plots.STYLES['ProbCover']
    if cpu:
        data=cpu_data()
        now=data[data.bank.eq(b)&data.condition.eq(c)]
        names={**refs,**{m:ARMS[m] for m in ['disagreement','smooth']}}
        ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='noisec_cpu_ref') if view=='Accuracy vs. reference' else None
        st.caption('The same labeled sets were evaluated with the 300-epoch CPU MLP and cosine 1NN. '
                   'This check covers 400, 800 and 1,400 labels at 20% and 50% symmetric noise and human noise.')
        curves,card=st.tabs(['Learning curves','Scorecard'])
        with curves:
            plots.draw(now,names,{'MLP':'cpu_mlp','Cosine 1NN':'one_nn'},ref,'noise_cpu',[400,800,1400])
        with card:
            st.subheader('All feature banks · same labels for both classifiers',anchor=False)
            st.caption('Each point compares with the strongest matched-radius ProbCover, MaxHerding or full-pool U-Herding score for that classifier.')
            st.dataframe(cpu_card(data),hide_index=True,width='stretch')
        return
    arms=GAUSSIAN if maximum else ARMS
    f,raw=read(maximum)
    t=f[f.bank.eq(b)&f.condition.eq(c)].sort_values('budget')
    refs['npc']=plots.HUMAN['npc']
    parent='MaxHerding' if maximum else 'ProbCover'
    chosen=st.multiselect('Variants',list(arms),default=list(arms)[:3],format_func=arms.get,key='noisec_curves_'+parent)
    names={**refs,**{m:arms[m] for m in chosen}}
    ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='noisec_ref_'+parent) if view=='Accuracy vs. reference' else None
    intro=('The first 100 labels and Gaussian kernel match MaxHerding. Only the target weight changes. ' if maximum else
           'The first 100 labels match ProbCover at its best fixed radius in the clean test sweep. ')
    st.caption(intro+'Only NPC filters labels with AUM. All curves use cosine 1NN. '
               'ProbCover’s test-based radius choice makes this comparison exploratory.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        df=t.melt(id_vars=['budget'],value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(df,names,{'Cosine 1NN':'one_nn'},ref,'closer_comparison',cov.BUDGETS)
        if t.npc.isna().any():st.caption('NPC stopped at 1,500 labels here. Later points are left blank.')
    with card:
        st.subheader('Paired results at 100–1,400 labels',anchor=False)
        st.caption('Each cell gives strict wins / budgets and mean gain in percentage points across all budgets. '
                   'Best of three uses the strongest MaxHerding, full-pool U-Herding and ProbCover score at each budget, '
                   'including earlier fixed radii. ¹ Released U-Herding is available for BYOL and SimCLR. '
                   'All controls also include six independent Fermat implementations. One noise draw per setting.')
        small=t[t.budget.isin(plots.HORIZON)]
        st.dataframe(pd.DataFrame([comparison(small,m,name) for m,name in arms.items()]),hide_index=True,width='stretch')
        method=st.selectbox('Compare one rule across all settings',list(arms),format_func=arms.get,key='noisec_rule_'+parent)
        st.dataframe(breakdown(f,method),hide_index=True,width='stretch')
        st.subheader('Different images selected at the same budget',anchor=False)
        part=raw[raw.bank.eq(b)&raw.condition.eq(c)&raw.method.eq(method)]
        st.dataframe(part[['budget','changed']].rename(columns={'budget':'Labels','changed':'Replacements vs. '+parent}),
                     hide_index=True,width='stretch')
