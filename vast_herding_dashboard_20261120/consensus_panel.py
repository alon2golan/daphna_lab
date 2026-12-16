"""Compare the same selections under two classifiers and both U-Herding controls."""
import numpy as np
import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import evidence_panel as ev, supported_panel as prev

KEY=ev.KEY
ARMS=['calibrated','consensus']
CONTROLS=['maxherding','uherding','published','pc','fine_pc']
NAMES={**prev.NAMES,'pc':'Earlier ProbCover','calibrated':'Calibrated margin','consensus':'Consensus margin',
       'now1':'Immediate discount · one radius','directed':'Shared votes · one radius',
       'directed_scalar':'Batch discount · one radius','mix_unit':'Shared votes · three radii',
       'mix_ball':'Ball average · three radii'}
ev.plots.STYLES[NAMES['calibrated']]=('#A34700','solid','square')
ev.plots.STYLES[NAMES['consensus']]=('#008251','solid','diamond')


def paired():
    q,h=prev.paired()
    q=q[q.condition.isin(['clean','cifar100n'])].copy()
    paths=pd.read_csv(ev.ROOT/'consensus_trials.csv')
    pin=pd.read_csv(ev.ROOT/'consensus_lock.csv')
    t=pd.read_csv(ev.ROOT/'consensus_readouts.csv')
    ev.verify(paths,270,'one_nn')
    ev.verify(t,1750,'cpu_mlp')
    joint=t.merge(paths,on=ev.PAIR,validate='one_to_one')
    pins=pin.merge(paths,on=ev.PAIR,validate='one_to_one')
    if (len(joint)!=210 or len(pin)!=190 or len(pins)!=190 or
            not t.groupby(KEY).size().eq(25).all() or t.method.nunique()!=25):
        raise ValueError('The two classifiers must use the locked acquisition histories')
    np.testing.assert_allclose(joint.one_nn_x,joint.one_nn_y,atol=1e-6)
    trial=paths[paths.method.isin(ARMS)].pivot(index=KEY,columns='method',values='one_nn')
    q=q.merge(trial.reset_index(),on=KEY,validate='one_to_one')
    if len(q)!=100 or q[ARMS].isna().any().any():
        raise ValueError('Missing 1NN acquisition pairs')
    frames={}
    for metric,archive in [('one_nn',q),('cpu_mlp',h)]:
        frame=t.pivot(index=KEY,columns='method',values=metric).reset_index()
        frame=frame.merge(archive[KEY+['pc65','originals']],on=KEY,validate='one_to_one')
        if len(frame)!=70 or not frame.pc65.notna().eq(frame.bank.eq('byol')).all():
            raise ValueError('Incomplete 100–1,400 label comparison')
        frame['cpu_previous']=frame[['maxherding','uherding','pc','fine_pc','pc65']].max(axis=1)
        best=frame[['cpu_previous','published']].max(axis=1)
        np.testing.assert_allclose(frame.originals,best if metric=='one_nn' else frame.cpu_previous,atol=1e-6)
        frame['originals']=best
        frames[metric]=frame.set_index(KEY).sort_index()
    a,n=frames['one_nn'],frames['cpu_mlp']
    if not a.index.equals(n.index):
        raise ValueError('The two classifiers have different budgets')
    cols=['published','maxherding','uherding','fine_pc','now3','positive','live_product',*ARMS]
    np.testing.assert_allclose(a[cols],q.set_index(KEY).loc[a.index,cols],atol=1e-6)
    methods=sorted(set(t.method)-set(CONTROLS))
    return q,a.reset_index(),n.reset_index(),methods


def score(q,h,c):
    rows=[]
    for b in ev.FOCUS:
        for title,frame in [('1NN',q),('MLP',h)]:
            g=frame[frame.condition.eq(c)&frame.bank.eq(b)&frame.budget.le(1400)]
            if not len(g):continue
            for m in ARMS:
                row={'Dataset and features':ev.study.NAMES[b],'Classifier':title,'Weight':NAMES[m]}
                for k,label in [('originals','Best of three'),('calibrated','Calibrated margin'),
                                ('live_product','Immediate product'),('now3','Immediate discount'),
                                ('positive','Positive square'),('maxherding','MaxHerding'),
                                ('published','Published U'),('uherding','Full-pool U'),
                                ('fine_pc','Fixed ProbCover'),('with_npc','Also include NPC')]:
                    row[label]=ev.ui.record(g[m]-g[k]) if m!=k and ev.available(g,[k]) else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def both(a,n,methods,c,bank=None):
    mask=a.condition.eq(c)
    if bank is not None:
        mask &= a.bank.eq(bank)
    aa,nn=a.loc[mask],n.loc[mask]
    assert len(aa)>0 and aa[KEY].equals(nn[KEY])
    rows=[]
    for m in methods:
        d1=(aa[m]-aa.originals).round(6)
        d2=(nn[m]-nn.originals).round(6)
        rows.append({'Selector':NAMES[m],'Both wins':int((d1.gt(0)&d2.gt(0)).sum()),'Pairs':len(aa),
                     '1NN':ev.ui.record(d1),'MLP':ev.ui.record(d2),
                     'MLP without published U':ev.ui.record(nn[m]-nn.cpu_previous)})
    return pd.DataFrame(rows).sort_values('Both wins',ascending=False,kind='stable')


def page(view):
    q,a,h,methods=paired()
    left,right=st.columns([1.25,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='cm_bank')
    options=['clean'] if b=='imagenet50' else ['clean','cifar100n']
    c=right.selectbox('Noise condition',options,format_func=ev.cov.ui.condition_name,key='cm_case')
    st.caption('Calibrated margin gives uncertain images more weight. Consensus margin also gives full '
               'uncertainty to images where the classifier and nearest labeled image disagree. '
               'Both use exactly the same first 100 images as Immediate product.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        bases=['originals','calibrated','live_product','now3','positive','maxherding','uherding','published','fine_pc']
        if b=='byol':bases.append('pc65')
        ref=ev.ui.reference(view,{m:names[m] for m in bases},'cm')
        for frame,field,title in [(h,'cpu_mlp','MLP · 300 epochs'),(q,'one_nn','Cosine 1NN')]:
            g=frame[frame.bank.eq(b)&frame.condition.eq(c)].sort_values('budget')
            if ref:g=g[g[ref].notna()]
            extra=['npc'] if field=='one_nn' else []
            ev.plot(g,{m:names[m] for m in ['consensus',*bases,*extra]},field,title,ref,g.budget.tolist())
        st.caption('Best of three takes the highest measured accuracy per budget across MaxHerding, '
                   'both U-Herding implementations and the fixed ProbCover controls. Published U ends '
                   'at 1,400 on SimCLR and ImageNet50. NPC uses AUM-retained labels with 1NN.')
    with card:
        st.caption('Strict wins and mean gain in percentage points at 100–1,400 labels. '
                   'One fixed seed. A dash means no matched comparison.')
        st.dataframe(score(q,h,c),hide_index=True,width='stretch')
        st.subheader('Which selectors win with both classifiers?')
        scope=st.radio('Compare selectors',['All feature banks',ev.study.NAMES[b]],horizontal=True,key='cm_scope')
        st.caption('Both wins counts pairs where the same selector beats the strongest of the three '
                   'reference families with both 1NN and MLP at that budget. The strongest reference '
                   'can differ by classifier. The last column omits published U to show its impact.')
        st.dataframe(both(a,h,methods,c,None if scope=='All feature banks' else b),hide_index=True,width='stretch')
