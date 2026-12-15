"""Radius sensitivity and peer-only ablations inside coverherding ablation."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

SIZES={'solo':'Graph agreement · no sharing',
       **{f'{key}{k}':f'{label} · {k} peers' for key,label in [('directed','Directed'),('reciprocal','Mutual')]
          for k in (3,39)}}
MULTI={f'ball{k}_{suffix}':f'{name} · {k} radii' for k in (7,3)
       for suffix,name in [('directed','Directed'),('mutual','Mutual'),('plain','ProbCover')]}
EXCLUDE={'pc_noself':'ProbCover · exclude self',
         **{f'{key}_no_{kind}':f'{text} · {suffix}' for key,text in [('directed','Directed'),('mutual','Mutual')]
            for kind,suffix in [('target','exclude self as target'),('vote','exclude own vote')]}}
VALIDATED={'val_cold_source':'Directed · validation radius','val_mutual_source':'Mutual · validation radius'}
VIEWS={'Several radii':MULTI,'Validation radius':VALIDATED,'Number of peers':SIZES,'Self-credit':EXCLUDE}
EXTRA={**MULTI,**VALIDATED,**SIZES,**EXCLUDE}
LEADS={study.PRIMARY:'Directed · 13 peers',study.MUTUAL:'Mutual · 13 peers'}
plots.STYLES.update({v:plots.STYLES[study.ARMS[k]] for k,v in LEADS.items()})
for group in VIEWS.values():
    for (key,label),color,symbol in zip(group.items(),
        ['#2167D0','#854BC4','#167C96','#846014','#67A11A','#C956A0'],
        ['square','cross','circle','triangle-down','star','diamond']):
        plots.STYLES[label]=(color,'solid',symbol)


def read():
    f=study.read_scores()
    meta=pd.read_csv(study.ROOT/'scale_validation.csv')
    selected=meta[meta.chosen].pivot(index='bank',columns='rule',values='radius')/1000
    if (len(meta)!=105 or len(selected)!=5 or selected.isna().any().any() or
        not meta.groupby(['bank','rule']).chosen.sum().eq(1).all()):
        raise ValueError('Expected one validation choice per selector and encoder')
    for (b,r),p in meta.groupby(['bank','rule']):
        assert p[p.chosen].radius.item()==p[p.correct.eq(p.correct.max())].radius.min()
    grid=pd.read_csv(study.ROOT/'scale_grid.csv')
    keys=['bank','condition','budget']
    grid=grid.rename(columns={m:'val_'+m for m in ['plain',*LEADS]})
    scores=f.merge(grid,on=keys,validate='one_to_one')
    if len(scores)!=980 or len(grid)!=980:
        raise ValueError('Incomplete sensitivity study')
    for m in LEADS:
        np.testing.assert_allclose(scores['historical_'+m],scores[m],atol=1e-5)
    if not scores[[*EXTRA,'val_plain','matched_cold_source','matched_mutual_source']].apply(
            lambda x:x.between(0,100)).all().all():
        raise ValueError('Missing scores')
    return scores,selected


def table(part,methods):
    rows=[]
    for m,name in methods.items():
        ref=part.fine_pc
        best=part.best3
        full=part.combined
        if m in VALIDATED:
            # Compare a validation-chosen selection with its exact matched parent, and
            # add both the matched and validation-chosen ProbCover to each envelope.
            ref=part['matched_'+m.removeprefix('val_')]
            other=pd.concat([ref,part.val_plain],axis=1).max(axis=1,skipna=False)
            best=np.maximum(best,other)
            full=np.maximum(full,other)
        row={'Selection':name,'vs. ProbCover¹':study.result(part[m]-ref),
             'Best of three':study.result(part[m]-best),
             'With NPC, published U and Fermat':study.result(part[m]-full)}
        rows.append(row)
    return pd.DataFrame(rows)


def page(view):
    left,right=st.columns([1.25,1])
    label=left.selectbox('Dataset and feature bank',list(cov.BANKS),index=1,key='radius_bank')
    b=cov.BANKS[label]
    case=right.selectbox('Noise condition',study.conditions(b),format_func=cov.ui.condition_name,key='radius_case')
    group=st.segmented_control('Check',list(VIEWS),default='Several radii',key='radius_check') or 'Several radii'
    scores,chosen=read()
    part=scores[scores.bank.eq(b)&scores.condition.eq(case)].sort_values('budget')
    step=.025
    middle=.85 if b=='imagenet50' else .625
    st.caption(f'ProbCover’s best fixed radius in the clean test sweep is {study.FINE[b]:.3f}. '
               f'The original two rules keep their {study.RADII[b]:.3f} radius. '
               'Only the selection changes. All curves use cosine 1NN.')
    refs={'fine_pc':f'ProbCover · {study.FINE[b]:.3f}', 'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding'],
          'npc':'Netta’s NPC'}
    plots.STYLES[refs['fine_pc']]=plots.STYLES['ProbCover']
    if group=='Validation radius':
        st.caption('Each method fixed one radius using clean validation accuracy. These additional labels '
                   'are outside the acquisition budget. The same choice applies to every noise setting.')
        used={study.FINE[b]}
        for key,col in [('val_plain','plain'),('matched_cold_source','cold_source'),('matched_mutual_source','mutual_source')]:
            r=chosen.loc[b,col]
            if r not in used:
                refs[key]=f'ProbCover · {r:.3f}'
                plots.STYLES[refs[key]]=(['#915C10','#8B367D','#6550C3'][len(used)-1],'solid','x')
                used.add(r)
    elif group=='Several radii':
        st.caption(f'Average the coverage indicator over seven radii from {middle-3*step:.3f} to {middle+3*step:.3f} '
                   f'or the middle three. The step is {step:.3f}. This gives more credit to closer images.')
    elif group=='Number of peers':
        st.caption('The sharing lists change. The original graph agreement still uses the same 13 neighbors.')
    else:
        st.caption('Exclude self as target sets the diagonal to zero after sharing. Exclude own vote removes it before sharing.')
    options=VIEWS[group]
    active=st.multiselect('Additional curves',list(options),default=list(options)[:2],format_func=options.get,
                          key='radius_methods_'+group)
    names={**refs,**LEADS,**{m:options[m] for m in active}}
    ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='radius_ref') if view=='Accuracy vs. reference' else None
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        df=part.melt(id_vars=['budget'],value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(df,names,{'Cosine 1NN':'one_nn'},ref,'rad_nn',cov.BUDGETS)
        if part[list(names)].isna().any().any():st.caption('NPC stopped after 1,500 here. The graph leaves missing scores blank.')
    with card:
        st.subheader('Performance at 100–1,400 labels',anchor=False)
        st.caption('Each cell gives strict wins / 14 and mean gain in pp. ¹ The first comparison uses the best fixed '
                   'ProbCover radius from the test sweep. For validation-selected curves it uses the exact matched radius. '
                   'Best of three takes the highest score at each budget across ProbCover, full-pool U-Herding and MaxHerding. '
                   'The last column adds NPC, published U where available and all six Fermat controls.')
        small=part[part.budget.isin(plots.HORIZON)]
        st.dataframe(table(small,{**LEADS,**options}),hide_index=True,width='stretch')
        st.subheader('Radii by dataset and encoder',anchor=False)
        st.caption('The validation column choices use the original held-out labels. Test-selected radii are exploratory.')
        rows=[]
        for bank,name in study.NAMES.items():
            rows.append({'Bank':name,'Original':study.RADII[bank], 'Best fixed PC · test':study.FINE[bank],
                         'PC · validation':chosen.loc[bank,'plain'], 'Directed · validation':chosen.loc[bank,'cold_source'],
                         'Mutual · validation':chosen.loc[bank,'mutual_source']})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        with st.expander('Compare one rule across all banks'):
            method=st.selectbox('Selection',list(options),format_func=options.get,key='radius_transfer_'+group)
            rows=[]
            for bank,name in study.NAMES.items():
                q=scores[scores.bank.eq(bank)&scores.condition.eq(case)&scores.budget.isin(plots.HORIZON)]
                if not q.empty:
                    row=table(q,{method:options[method]}).iloc[0].to_dict()
                    row['Selection']=name
                    rows.append(row)
            st.dataframe(pd.DataFrame(rows),width='stretch',hide_index=True)
