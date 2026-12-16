"""Compare exact angular collision weights on the immediate shared coverage kernel."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import evidence_panel as ev, vote_panel as vote

KEY=ev.KEY
NAMES={**vote.TITLES,'angular':'Angular buckets','excess':'Above chance',
       'twoview':'Two views','positive':'Positive square'}
ARMS=['positive','angular','excess','twoview']
for k,color,symbol in [('angular','#BD3D00','diamond'),('positive','#00815B','circle'),
                       ('excess','#095DBC','square'),('twoview','#B00075','triangle-up'),
                       ('instantf','#6A4A9C','cross')]:
    ev.plots.STYLES[NAMES[k]]=(color,'solid',symbol)


def paired():
    data,neural,_=vote.paired(*ev.paired())
    t=pd.concat([pd.read_csv(ev.ROOT/f'{stem}_trials.csv') for stem in ('angular','angular_extra')])
    h=pd.read_csv(ev.ROOT/'angular_mlp.csv')
    ev.verify(t,3920,'one_nn')
    ev.verify(h,140,'cpu_mlp')
    shared=t.merge(pd.concat([vote.read('online'),vote.read('other')]),on=KEY+['seed','annotation_sha256'],validate='many_to_one')
    fitted=h.merge(t,on=ev.PAIR,validate='one_to_one')
    if (len(shared)!=3920 or len(fitted)!=140 or set(h.method)!=set(ARMS[:2])
            or set(t.method)!=set(ARMS) or not t.vs_parent.between(0,t.budget-1).all()):
        raise ValueError('Missing or unpaired angular measurements')
    np.testing.assert_allclose(fitted.one_nn_x,fitted.one_nn_y,atol=1e-6)
    def combine(raw,metric,controls,count):
        values=raw.pivot(index=KEY,columns='method',values=metric).reset_index()
        if len(values)!=count or values.isna().any().any():
            raise ValueError('Incomplete angular curves')
        result=values.merge(controls,on=KEY,validate='one_to_one')
        if len(result)!=count:
            raise ValueError('Incomplete references')
        return result
    return combine(t,'one_nn',data,980),combine(h,'cpu_mlp',neural,70)


def score(data,neural,c):
    rows=[]
    for b in ev.study.NAMES:
        for label,frame in [('1NN',data),('MLP',neural)]:
            g=frame[frame.bank.eq(b)&frame.condition.eq(c)&frame.budget.le(1400)]
            for m in ev.available(g,ARMS):
                p='instantf' if m=='twoview' else 'now3'
                row={'Dataset and features':ev.study.NAMES[b],'Classifier':label,'Weight':NAMES[m]}
                for k,title in [('originals','Best of three'),(p,'Direct control'),('maxherding','MaxHerding'),
                                ('uherding','U-Herding'),('published','Released U'),('fine_pc','Fixed ProbCover'),
                                ('with_npc','Include NPC'),('extended','Extended')]:
                    row[title]=ev.ui.record(g[m]-g[k]) if ev.available(g,[k]) else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def page(view):
    left,right=st.columns([1.25,1])
    b=left.selectbox('Dataset and feature bank',list(ev.study.NAMES),format_func=ev.study.NAMES.get,key='angular_bank')
    c=right.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='angular_case')
    q,h=paired()
    data=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    neural=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget')
    st.caption('Only the weight changes. Positive square ignores negative similarities. Angular buckets counts '
               'how often two images fall on the same side of several random splits. All rules use the same '
               'three radii and update after each selection, before seeing any labels.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        common=['originals','now3','instantf','maxherding','uherding','fine_pc']
        if b=='byol':
            common.append('pc65')
        ref=ev.ui.reference(view,{m:names[m] for m in common},'angular')
        st.caption('Best of three uses the strongest measured MaxHerding, U-Herding or ProbCover result at each '
                   'budget. The direct control is Immediate discount. Two views uses Immediate average overlap.')
        if len(neural):
            ev.plot(neural,{m:names[m] for m in common+ARMS[:2]},'cpu_mlp','MLP · 300 epochs',ref,list(range(100,1401,100)))
        else:
            st.caption('Only 1NN was evaluated here. MLP is available on the three primary banks for clean and human labels.')
        extra=ev.available(data,['npc'])+(['published'] if data.published.notna().any() else [])
        ev.plot(data,{m:names[m] for m in common+extra+ARMS},'one_nn','Cosine 1NN',ref,ev.cov.BUDGETS)
    with card:
        st.caption('Strict wins out of 14 budgets and mean change in percentage points at 100–1,400 labels. '
                   'Include NPC adds AUM-filtered 1NN. Extended also checks the other measured coverage methods. '
                   'A dash means no matched results. Only Angular buckets advanced on validation. '
                   'Positive square was added to MLP after seeing the 1NN scores.')
        st.dataframe(score(q,h,c),hide_index=True,width='stretch')
        if len(neural):
            st.subheader('Paired 1NN intervals',anchor=False)
            st.caption('5,000 resamples within test classes, keeping each image’s 14 predictions together. '
                       'The full-pool comparison excludes released U-Herding. Intervals condition on these '
                       'orders and do not account for choosing methods after inspecting results.')
            v=pd.read_csv(ev.ROOT/'angular_intervals.csv')
            rows=[]
            for r in v[v.condition.eq(c)].itertuples():
                rows.append({'Dataset and features':ev.study.NAMES[r.bank],'Weight':NAMES[r.method],
                             'Reference':'Full-pool best of three' if r.reference=='best3' else NAMES[r.reference],
                             'Mean gain (pp)':round(r.mean_pp,2),'95% interval (pp)':f'[{r.lower:+.2f}, {r.upper:+.2f}]'})
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
