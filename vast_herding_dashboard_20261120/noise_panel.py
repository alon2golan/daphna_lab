"""One acquisition change per row. All noisy annotations stay in the 1NN classifier."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

ARMS={'disagreement':'Closer · disagreement','reliability':'Closer · reliability',
      'smooth':'Closer · smoothed votes','floor':'Closer · expanded ball','peers':'Closer · 13 peers only'}
for label,color,symbol in zip(ARMS.values(),['#006B52','#C33250','#206EC3','#B36700','#694493'],
                              ['diamond','square','triangle-up','star','cross']):
    plots.STYLES[label]=(color,'solid',symbol)
KEY=['bank','condition','budget']


def read():
    f=study.read_scores()
    df=pd.read_csv(study.ROOT/'noise_comparison.csv')
    if (len(df)!=len(ARMS)*980 or set(df.method)!=set(ARMS) or not df.seed.eq(0).all()
        or not df.radius.eq(df.bank.map(study.FINE)).all() or not df.one_nn.between(0,100).all()
        or not df.changed.between(0,df.budget-100).all()
        or not df.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        or not df.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Incomplete closer-vote comparison')
    first=df[df.budget.eq(100)]
    if not first.groupby(KEY).membership_key.nunique().eq(1).all():
        raise ValueError('Initial labels differ')
    wide=df.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    t=f.merge(wide,on=KEY,validate='one_to_one')
    if len(t)!=980 or t[list(ARMS)].isna().any().any():
        raise ValueError('Unmatched noise draws')
    first=t[t.budget.eq(100)]
    for m in ARMS:
        np.testing.assert_allclose(first[m],first.fine_pc,atol=1e-6)
    return t,df


def comparison(t,m,label):
    row={'Selection':label}
    for r,k in [('fine_pc','Matched ProbCover'),('best3','Best of three'),('npc','NPC'),
                ('all','With NPC and released U¹'),('combined','Also with Fermat'),
                ('disagreement','vs. disagreement')]:
        row[k]=study.result(t[m]-t[r]) if m!=r else '—'
    return row


def breakdown(t,method):
    rows=[]
    for b,name in study.NAMES.items():
        part=t[t.bank.eq(b)&t.budget.isin(plots.HORIZON)]
        for key,label in [('clean','Clean'),('sym','Symmetric 20–50%'),('asym','Asymmetric 20–50%'),
                          ('cifar100n','CIFAR-100N · human')]:
            g=part[part.condition.str.startswith(key)]
            if b=='imagenet50' and key=='cifar100n':
                continue
            assert len(g)==(56 if key in ('sym','asym') else 14)
            row={'Bank':name,'Labels':label}
            for r,k in [('fine_pc','ProbCover'),('best3','Best of three'),('npc','NPC'),('combined','All controls')]:
                d=(g[method]-g[r]).round(6)
                assert d.notna().all()
                row[k]=f'{d.gt(0).sum()}/{len(d)} ({d.mean():+.2f})'
            rows.append(row)
    return pd.DataFrame(rows)


def page(view):
    left,right=st.columns([1.25,1])
    label=left.selectbox('Dataset and feature bank',list(cov.BANKS),key='noisec_bank')
    b=cov.BANKS[label]
    c=right.selectbox('Noise condition',study.conditions(b),format_func=cov.ui.condition_name,key='noisec_case')
    f,raw=read()
    t=f[f.bank.eq(b)&f.condition.eq(c)].sort_values('budget')
    refs={'fine_pc':f'ProbCover · {study.FINE[b]:.3f}','maxherding':'MaxHerding',
          'uherding':plots.HUMAN['uherding'],'npc':plots.HUMAN['npc']}
    plots.STYLES[refs['fine_pc']]=plots.STYLES['ProbCover']
    chosen=st.multiselect('Variants',list(ARMS),default=list(ARMS)[:3],format_func=ARMS.get,key='noisec_curves')
    names={**refs,**{m:ARMS[m] for m in chosen}}
    ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='noisec_ref') if view=='Accuracy vs. reference' else None
    st.caption('The same first 100 labels come from ProbCover at its best fixed radius in the clean test sweep. '
               'Each variant then chooses different images. Only NPC filters labels with AUM. '
               'All curves use cosine 1NN. The test-based radius choice makes this exploratory.')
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
        st.dataframe(pd.DataFrame([comparison(small,m,name) for m,name in ARMS.items()]),hide_index=True,width='stretch')
        method=st.selectbox('Compare one rule across all settings',list(ARMS),format_func=ARMS.get,key='noisec_rule')
        st.dataframe(breakdown(f,method),hide_index=True,width='stretch')
        st.subheader('Different images selected at the same budget',anchor=False)
        part=raw[raw.bank.eq(b)&raw.condition.eq(c)&raw.method.eq(method)]
        st.dataframe(part[['budget','changed']].rename(columns={'budget':'Labels','changed':'Replacements vs. ProbCover'}),
                     hide_index=True,width='stretch')
