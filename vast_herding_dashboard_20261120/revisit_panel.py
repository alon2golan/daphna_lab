"""Acquisition ablations on the same ProbCover balls and observed labels."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import evidence_panel as ev

KEY = ev.KEY
PILOT = ['sym20','sym50','cifar100n']
ALT = {'byol':0.65,'imagenet50':0.85}
TITLES = {**ev.TITLES, 'originals':'Best of three at each budget',
          'disagreement':'Closer disagreement', 'missing_class':'Missing class',
          'two_limit':'Stop after two', 'half':'Halve after each label', 'free':'First repeat free',
          'risk':'Estimated error discount', 'count':'Count only', 'territory':'Cap per region',
          'inside':'Cap covered targets only', 'outside':'Space between batches',
          'separated':'Space every selection', 'pc_target':'Disagreement on uncovered only',
          'pc_outside':'ProbCover with spaced batches'}
GROUPS = {'Center selection':['separated','outside','pc_outside','pc_target'],
          'Vote decay':['half','risk','free','count','two_limit'],
          'Region cap':['territory','inside']}
DETAIL = {
    'Center selection':'Space every selection blocks a new center near any earlier choice, including one in '
                       'the same batch. Space between batches checks only images whose labels are known. '
                       'The other two curves isolate changes to ordinary ProbCover.',
    'Vote decay':'A target has fewer votes when its ball already contains more observed labels. '
                 'Missing class is the direct control for both discounts and First repeat free.',
    'Region cap':'A region contains all targets closest to the same labeled image. '
                 'The maximum credit for a whole region equals its best single-center gain.'}
for key, color, marker in [
    ('originals','#182533','star'),
    ('disagreement','#BD3600','diamond'), ('missing_class','#AC3700','triangle-down'),
    ('two_limit','#8A5640','cross'), ('risk','#015DAC','square'), ('free','#A50082','triangle-up'),
    ('count','#636800','cross'), ('half','#00805E','diamond'), ('territory','#00805E','diamond'),
    ('inside','#0069BD','square'), ('separated','#00805E','circle'), ('outside','#015DAC','square'),
    ('pc_target','#AB0070','triangle-up'), ('pc_outside','#636800','cross')]:
    ev.plots.STYLES[TITLES[key]]=(color,'solid',marker)


def read(kind):
    return pd.concat([pd.read_csv(ev.ROOT/f'{prefix}_{kind}.csv')
                      for prefix in ('revisit','limit','guard')],ignore_index=True)


def paired():
    raw,heads = read('trials'),read('mlp')
    ev.verify(raw,5140,'one_nn')
    ev.verify(heads,231,'cpu_mlp')
    current = raw[raw.method.ne('previous_pc')]
    if (not raw.groupby(KEY[:2]+['method']).size().eq(20).all()
            or not current.changed.between(0,current.budget-100).all()
            or not current.radius.eq(current.bank.map(ev.study.FINE)).all()):
        raise ValueError('Incorrect budget, radius or membership change')
    parent = current[current.method.eq('fine_pc')]
    first = current[current.budget.eq(100)]
    match = first.merge(parent,on=KEY+['seed','membership_key','annotation_sha256'],validate='many_to_one')
    if len(match)!=len(first) or len(parent)!=580:
        raise ValueError('The first ProbCover batches do not match')
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1e-6)
    ref = heads.method.isin(['maxherding','uherding'])
    compare = pd.concat([raw,pd.read_csv(ev.ROOT/'noise_mlp.csv').query('method in ["maxherding","uherding"]')])
    fits = heads.merge(compare,on=ev.PAIR,validate='one_to_one')
    if len(fits)!=len(heads) or ref.sum()!=48:
        raise ValueError('Unpaired neural evaluation')
    np.testing.assert_allclose(fits.one_nn_x,fits.one_nn_y,atol=1e-6)
    np.testing.assert_allclose(fits.dropna(subset=['cpu_mlp_y']).cpu_mlp_x, fits.cpu_mlp_y.dropna(),atol=1e-6)
    refs = ev.previous.paired()[0]
    keep = KEY+['originals','uherding','maxherding','fine_pc','published','npc']
    q = raw.pivot(index=KEY, columns='method',values='one_nn').reset_index()
    q = q.merge(refs[keep],on=KEY,suffixes=('','_archived'),validate='one_to_one')
    np.testing.assert_allclose(q.fine_pc,q.fine_pc_archived,atol=1e-6)
    h = heads.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    if len(q)!=580 or len(h)!=24 or not h.budget.isin([400,800,1400]).all():
        raise ValueError('Pilot and full grid have different scopes')
    for f in (q,h):
        if not f.previous_pc.notna().eq(f.bank.isin(ALT)).all():
            raise ValueError('Missing alternative ProbCover control')
        f['originals']=f[[k for k in ('originals','maxherding','uherding','fine_pc','previous_pc') if k in f]].max(axis=1)
    return q,h


def scoreboard(q,h,c,arms):
    rows=[]
    for b in ev.FOCUS:
        for name,frame in [('1NN',q),('MLP',h)]:
            t=frame[frame.bank.eq(b)&frame.condition.eq(c)&frame.budget.le(1400)]
            for m in ev.available(t,arms):
                row={'Dataset and features':ev.study.NAMES[b],'Classifier':name,'Selection rule':TITLES[m]}
                for r,k in [('originals','Best of three'),('fine_pc','ProbCover'),('maxherding','MaxHerding'),
                            ('uherding','U-Herding'),('published','Released U'),('npc','NPC'),
                            ('disagreement','Closer disagreement'),('missing_class','Missing class')]:
                    row[k]=ev.ui.record(t[m]-t[r]) if m!=r and ev.available(t,[r]) else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def page(view):
    left,right=st.columns([1.25,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='revisit_bank')
    c=right.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='revisit_case')
    pilot=c in PILOT
    group=st.selectbox('Comparison',list(GROUPS) if pilot else list(GROUPS)[:2],key='revisit_group')
    q,h=paired()
    s=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    neural=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget')
    base='missing_class' if group=='Vote decay' else 'disagreement'
    arms=ev.available(s,GROUPS[group])
    st.caption(DETAIL[group])
    st.caption('The full pilot includes 20% and 50% symmetric noise plus CIFAR-100N. Only selected rules '
               'continue to the other conditions. The first 100 labels match ProbCover.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**TITLES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        common=[base,'originals','maxherding','uherding','fine_pc']
        if b in ALT:
            common.append('previous_pc')
            names['previous_pc']=f'ProbCover · {ALT[b]:.3f}'
            ev.plots.STYLES[names['previous_pc']]=('#945616','solid','triangle-down')
        ref=ev.ui.reference(view,{m:names[m] for m in common},'revisit_'+base)
        fitted=ev.available(neural,arms)
        if fitted:
            ev.plot(neural,{m:names[m] for m in common+fitted},'cpu_mlp','MLP · 300 epochs',ref,[400,800,1400])
            st.caption('The MLP comparison covers three budgets. Curves below include all 20 budgets with 1NN.')
        else:
            st.caption('This condition has only 1NN results. Select symmetric 20% or 50% for paired MLP measurements.')
        extra=ev.available(s,['npc'])+(['published'] if s.published.notna().any() else [])
        ev.plot(s,{m:names[m] for m in common+extra+arms},'one_nn','Cosine 1NN',ref,ev.cov.BUDGETS)
        st.caption('Best of three takes the highest measured MaxHerding, U-Herding or ProbCover score at '
                   'each budget, including earlier radii and released U-Herding where measured. NPC uses the '
                   'AUM-retained set with 1NN. All new rules keep every observed label.')
    with card:
        st.subheader('Paired changes in test accuracy',anchor=False)
        st.caption('Strict wins / budgets and mean gain in percentage points, including ties and losses. '
                   '1NN covers 100–1,400 labels. MLP covers 400, 800 and 1,400. Each synthetic condition uses '
                   'one fixed noise draw. A dash means no comparison.')
        st.dataframe(scoreboard(q,h,c,[base,*arms]),hide_index=True,width='stretch')
        if group=='Center selection':
            d=pd.read_csv(ev.ROOT/'guard_conflict.csv')
            d=d[d.condition.eq(c)&d.budget.isin([400,800,1400])].pivot_table(index='bank',columns='method',values='conflict')
            st.subheader('Conflicting labels nearby',anchor=False)
            st.caption('Percentage of labeled images with a different observed label inside their ball, averaged '
                       'at the same three budgets. The first batch is shared and can contain nearby pairs.')
            d=d[['fine_pc',base,*arms]].rename(index=ev.study.NAMES,columns=TITLES).rename_axis('Dataset and features')
            st.dataframe((100*d).round(2).reset_index(),hide_index=True,width='stretch')
