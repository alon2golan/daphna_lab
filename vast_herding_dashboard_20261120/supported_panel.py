"""When should uncertainty downweight a target during a batch?"""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import angular_panel as angular, evidence_panel as ev

KEY=ev.KEY
ARMS=['live_product','supported']
NAMES={**angular.NAMES,'live_product':'Immediate product','supported':'Support-weighted uncertainty'}
ev.plots.STYLES[NAMES['live_product']]=('#025DC2','solid','diamond')
ev.plots.STYLES[NAMES['supported']]=('#AD0066','solid','triangle-up')


def paired():
    q,h=angular.paired()
    t=pd.concat([pd.read_csv(ev.ROOT/f'{stem}_trials.csv') for stem in ('supported','supported_extra')])
    net=pd.read_csv(ev.ROOT/'supported_mlp.csv')
    ev.verify(t,680,'one_nn')
    ev.verify(net,70,'cpu_mlp')
    original=angular.vote.read('online')
    first=t.merge(original,on=KEY+['seed','annotation_sha256'],validate='many_to_one')
    fit=net.merge(t,on=ev.PAIR,validate='one_to_one')
    if (len(first)!=680 or not t.vs_parent.between(0,t.budget-100).all()
            or set(net.method)!={'live_product'} or len(fit)!=70):
        raise ValueError('Incomplete paired immediate product measurements')
    np.testing.assert_allclose(fit.one_nn_x,fit.one_nn_y,atol=1e-6)
    data=q.merge(t.pivot(index=KEY,columns='method',values='one_nn').reset_index(),on=KEY,validate='one_to_one')
    neural=h.merge(net[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'live_product'}),on=KEY,validate='one_to_one')
    if (len(data)!=580 or len(neural)!=70 or data.live_product.isna().any()
            or not data.supported.notna().eq(data.condition.isin(['clean','cifar100n'])).all()):
        raise ValueError('Missing selector pairs or synthetic conditions')
    for frame in [data,neural]:
        start=frame[frame.budget.eq(100)]
        np.testing.assert_allclose(start.live_product,start.now3,atol=1e-6)
    return data,neural


def score(q,h,c):
    rows=[]
    for b in ev.FOCUS:
        for title,frame in [('1NN',q),('MLP',h)]:
            g=frame[frame.condition.eq(c)&frame.bank.eq(b)&frame.budget.le(1400)]
            for m in ev.available(g,ARMS):
                r={'Dataset and features':ev.study.NAMES[b],'Classifier':title,'Weight':NAMES[m]}
                for k,label in [('originals','Best of three'),('now3','Immediate discount'),('times','Batch product'),
                                ('live_product','Immediate product'),('positive','Positive square'),('maxherding','MaxHerding'),
                                ('uherding','U-Herding'),('published','Released U'),('fine_pc','Fixed ProbCover'),
                                ('with_npc','Include NPC'),('extended','Extended')]:
                    r[label]=ev.ui.record(g[m]-g[k]) if m!=k and ev.available(g,[k]) else '—'
                rows.append(r)
    return pd.DataFrame(rows)


def page(view,b,c):
    q,h=paired()
    g=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    n=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget')
    st.caption('Immediate product combines feature uncertainty with the graph discount. Compare with Immediate '
               'discount to isolate uncertainty, or Feature votes with discount to isolate the timing change. '
               'Support-weighted uncertainty uses less uncertainty where labeled examples are scarce.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        bases=['originals','now3','times','positive','maxherding','uherding','fine_pc']
        if b=='byol':
            bases.append('pc65')
        ref=ev.ui.reference(view,{m:names[m] for m in bases},'supported')
        if len(n):
            ev.plot(n,{m:names[m] for m in bases+['live_product']},'cpu_mlp','MLP · 300 epochs',ref,list(range(100,1401,100)))
        else:
            st.caption('Only Immediate product advanced to synthetic noise, evaluated by 1NN.')
        extra=ev.available(g,['npc'])+(['published'] if g.published.notna().any() else [])
        ev.plot(g,{m:names[m] for m in bases+extra+ev.available(g,ARMS)},'one_nn','Cosine 1NN',ref,ev.cov.BUDGETS)
        st.caption('Best of three takes the strongest available reference at each budget. NPC uses AUM filtering '
                   'with 1NN. All new selectors keep all their observed labels.')
    with card:
        st.caption('Strict wins / 14 budgets and average change in accuracy points across 100–1,400 labels. '
                   'Batch product means Feature votes with discount. Only the timing changes relative to '
                   'Immediate product. Include NPC adds AUM-filtered 1NN. A dash means no matched comparison.')
        st.dataframe(score(q,h,c),hide_index=True,width='stretch')
