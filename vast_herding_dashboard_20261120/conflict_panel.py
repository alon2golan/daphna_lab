"""One weight change, with a separate check against all seven archived radii."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots
from vast_herding_dashboard_20261120 import transfer_panel as study
from vast_herding_dashboard_20261120.direction_panel import record

PARENT='disagreement'
NEW='repeat_discount'
BANKS=['byol','simclr','imagenet50']
ORIGINAL=dict(byol=.65,simclr=.65,imagenet50=.85)
KEY=['bank','condition','budget']
ARMS={PARENT:'Closer disagreement',NEW:'Repeat discount'}
COLORS={PARENT:('#006B52','diamond'),NEW:('#D04E02','circle'),
        'tuned':('#182533','star'),'adversarial':('#9452AA','triangle-up'),
        'fine':('#BD2357','hexagon')}


def read():
    rows=pd.read_csv(study.ROOT/'conflict_panel.csv',dtype={'draw':str})
    if (len(rows)!=2288 or rows.duplicated(KEY+['panel','draw']).any()
        or not rows.annotation_sha256.str.fullmatch('[0-9a-f]{64}').all()
        or not rows.groupby(['bank','condition','draw']).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Noise identity or paired budget mismatch')
    required=[*ARMS,'probcover','fine','maxherding','tuned','adversarial']
    if not rows[required].apply(lambda s:s.between(0,100)).all().all():
        raise ValueError('Invalid or missing comparison score')
    original=rows.panel.eq('original')
    suffix=rows.condition.str.startswith('asym')
    has_u=original|~suffix
    published=has_u&(rows.budget.le(1400)|rows.bank.eq('byol'))
    if (not rows.released_uherding.notna().eq(published).all()
            or not rows.uherding.notna().eq(has_u).all()
            or not rows.n_u.eq(has_u.astype(int)+published.astype(int)).all()
            or rows.loc[~original,'npc'].notna().any()
            or rows.loc[original&rows.budget.le(1400),'npc'].isna().any()):
        raise ValueError('Unexpected U-Herding or NPC coverage')
    expected=rows[['probcover','fine','maxherding','uherding','released_uherding']].max(axis=1)
    np.testing.assert_allclose(rows.tuned,expected,atol=1.e-6,rtol=0)
    if (rows.adversarial<rows.tuned-1.e-6).any():
        raise ValueError('Seven radii must include the fixed radii')
    first=rows[rows.budget.eq(100)]
    for m in ARMS:np.testing.assert_allclose(first[m],first.probcover,atol=1.e-6,rtol=0)
    for key,g in rows.groupby(['panel','bank','condition']):
        panel,b,c=key
        seeds=({'fixed'} if c=='cifar100n' else {'0'} if panel=='original' else set(map(str,range(2026121511,2026121516))))
        budgets=range(100,2001 if panel=='original' else 1401,100)
        if (b not in BANKS or c not in study.conditions(b) or set(g.draw)!=seeds
                or g.annotation_sha256.nunique()!=len(seeds) or len(g)!=len(budgets)*len(seeds)
                or set(g.budget)!=set(budgets) or (panel=='repeat' and c=='clean')):
            raise ValueError('Incomplete paired group '+str(key))
    return rows


def summary(data):
    records=[]
    for (bank,c),part in data[data.budget.le(1400)].groupby(['bank','condition']):
        mean=part.groupby('budget').mean(numeric_only=True)
        if len(mean)!=14:raise ValueError('Expected 14 paired budgets')
        row={'Dataset and features':study.NAMES[bank],'Noise':cov.ui.condition_name(c),
             'U-Herding':'Both' if part.n_u.min()==2 else 'Unavailable'}
        for m in ARMS:
            for r,label in [('tuned','fixed'),('adversarial','seven radii')]:
                row[ARMS[m]+' vs. '+label]=record(mean[m]-mean[r])
        row['Discount vs. disagreement']=record(mean[NEW]-mean[PARENT])
        row['Disagreement vs. NPC']=record(mean[PARENT]-mean.npc) if mean.npc.notna().all() else '—'
        diff=(part[PARENT]-part.tuned).groupby(part.draw).mean()
        row['Positive draws']=f'{diff.gt(0).sum()}/{len(diff)}'
        records.append(row)
    return pd.DataFrame(records)


def regimes(data):
    t=data[data.budget.le(1400)].copy()
    t['regime']=t.condition.str.replace(r'[0-9]+$','',regex=True)
    t['with_npc']=t[['npc','tuned']].max(axis=1,skipna=False)
    records=[]
    for code,g in t.groupby('regime'):
        means=g.groupby(KEY).mean(numeric_only=True)
        for m,n in ARMS.items():
            row={'Regime':{'clean':'Clean','sym':'Symmetric 20–50%','asym':'Asymmetric 20–50%',
                           'cifar100n':'CIFAR-100N'}[code],'Method':n}
            row['Reference families']='MH + PC' if g.n_u.eq(0).all() else 'MH + PC + U'
            for r,col in [('tuned','Fixed radii'),('adversarial','Seven radii'),('with_npc','Fixed + NPC')]:
                row[col]=record(means[m]-means[r]) if means[r].notna().all() else '—'
            records.append(row)
    return pd.DataFrame(records)


def head_check(data):
    cpu=pd.read_csv(study.ROOT/'conflict_heads.csv')
    q=cpu.merge(data[data.panel.eq('original')],on=KEY+['annotation_sha256'],validate='one_to_one')
    if len(q)!=51 or set(q.budget)!={400,800,1400}:raise ValueError('Missing historical MLP controls')
    for m in [PARENT,'probcover']:
        np.testing.assert_allclose(q[m+'_x'],q[m+'_y'],atol=1e-6)
    rows=[]
    for regime,g in q.groupby(q.condition.str.replace(r'[0-9]+$','',regex=True)):
        rows.append({'Regime':{'clean':'Clean','sym':'Symmetric 20–50%','cifar100n':'CIFAR-100N'}[regime],
            '1NN vs. ProbCover':record(g.disagreement_x-g.probcover_x),'MLP vs. ProbCover':record(g.gain)})
    return pd.DataFrame(rows)


def page(view):
    t=read()
    default='repeat' if st.query_params.get('study')=='closer-pairs' else 'original'
    group=st.segmented_control('Annotations',['original','repeat'],format_func={'original':'Original draw',
              'repeat':'Five paired draws'}.get,default=default,key='pairs_panel') or default
    raw=t[t.panel.eq(group)]
    l,r=st.columns([1.25,1])
    b=l.selectbox('Dataset and feature bank',BANKS,format_func=study.NAMES.get,key='pairs_bank')
    cases=[c for c in study.conditions(b) if group=='original' or c!='clean']
    case=r.selectbox('Noise condition',cases,format_func=cov.ui.condition_name,key='pairs_case_'+group)
    data=raw[raw.bank.eq(b)&raw.condition.eq(case)]
    g=data.groupby('budget',as_index=False).mean(numeric_only=True)
    two=g.n_u.eq(0).all()
    names={'tuned':'Best of two · fixed radii' if two else 'Best of three · fixed radii',
           'adversarial':'Best of two · seven radii' if two else 'Best of three · seven radii',
           **ARMS,'probcover':f'ProbCover · {ORIGINAL[b]:.3f}',
           'fine':f'ProbCover · {study.FINE[b]:.3f}','maxherding':'MaxHerding',
           'uherding':plots.HUMAN['uherding'],'released_uherding':plots.HUMAN['released_uherding'],
           'npc':plots.HUMAN['npc']}
    names={k:v for k,v in names.items() if g[k].notna().any() and (k!='fine' or b!='simclr')}
    for m,style in COLORS.items():
        if m in names:plots.STYLES[names[m]]=(style[0],'solid',style[1])
    plots.STYLES[names['probcover']]=plots.STYLES['ProbCover']
    st.caption(f'Both methods start with the same 100 ProbCover images at radius {ORIGINAL[b]:.3f}. '
               'Repeat discount reduces a vote when that pair of classes often disagrees among labeled neighbors. '
               'The classifier is cosine 1NN throughout.')
    if group=='repeat':
        if case=='cifar100n':
            st.caption('The human vector is fixed. This panel shows one refit of each U-Herding control '
                       'on the same labels. Original draw shows their archived runs. '
                       'Selections differed at some budgets. These are not independent label draws.')
        else:
            st.caption('Five matched noise draws. The strongest control is chosen within each draw and budget before averaging.')
        if two:
            st.warning('These asymmetric draws have only MaxHerding and ProbCover controls. '
                       'Select Original draw for the U-Herding and NPC comparison.')
        else:
            st.caption('These draws include both U-Herding runs. NPC is available in Original draw.')
    else:
        st.caption('NPC uses AUM-retained labels and the same 1NN evaluation. Published U-Herding may end at '
                   '1,400. Missing points are left blank.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=st.selectbox('Reference',list(names),format_func=names.get,key='pairs_ref_'+group) if view=='Accuracy vs. reference' else None
        if ref:g=g[g[ref].notna()]
        series=g.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(series,names,{'Cosine 1NN':'one_nn'},ref,'closer_pair',g.budget.tolist())
        st.caption('Fixed radii use the better of matched ProbCover and the earlier clean test sweep. '
                   'Seven radii gives ProbCover its best result at each budget in hindsight. '
                   'The other controls stay fixed. NPC is separate from both comparisons.')
    with card:
        st.caption('Strict budget wins and average gain in percentage points at 100–1,400 labels. '
                   'Positive draws count how often Closer disagreement beat the fixed controls on average. '
                   'The budgets share images.')
        st.caption('MH means MaxHerding, PC means ProbCover and U includes both U-Herding versions. '
                   'Fixed + NPC adds 1NN on the labels that NPC retained. A dash indicates missing controls.')
        st.dataframe(regimes(raw),hide_index=True,width='stretch')
        st.markdown('**Selected noise condition**')
        st.dataframe(summary(raw[raw.condition.eq(case)]),hide_index=True,width='stretch')
        st.markdown('**All noise settings**')
        st.caption('The fixed and seven-radius columns compare to MaxHerding and ProbCover, with both U-Herding '
                   'runs where indicated. The U-Herding column shows which comparisons are complete.')
        st.dataframe(summary(raw),hide_index=True,width='stretch')
        st.markdown('**Does the 1NN result transfer to an MLP?**')
        st.caption('Original draw only. Closer disagreement against matched ProbCover at 400, 800 and '
                   '1,400 labels. The same selected images feed 1NN and the 300-epoch MLP. '
                   'Repeat discount has only been evaluated with 1NN.')
        st.dataframe(head_check(t),hide_index=True,width='stretch')
        st.download_button('Download paired scores',raw.to_csv(index=False),'closer_'+group+'.csv',
                           'text/csv',key='pairs_csv_'+group)
