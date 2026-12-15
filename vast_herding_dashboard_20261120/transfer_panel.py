"""Five feature banks, one fixed acquisition rule. No selection of the best method by dataset."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import covherding_followup as plots
from vast_herding_dashboard_20261120 import covherding as cov

ROOT, HORIZON = plots.ROOT, plots.HORIZON
PRIMARY = 'cold_source'
SIMPLE = 'cold_spread'
ARMS = {m: plots.SHARED[m] for m in
        (PRIMARY, SIMPLE, 'nearest_spread', 'source', 'spread', 'nearest_source')}
BASE = {'plain':'ProbCover', 'maxherding':'MaxHerding', 'uherding':plots.HUMAN['uherding']}
NAMES = {v:k for k,v in cov.BANKS.items()}
RADII = {'byol':.60, 'simclr':.65, 'barlow':.65, 'moco':.65, 'imagenet50':.85}


def conditions(b):
    return ['clean', *cov.SYNTHETIC] + (['cifar100n'] if b != 'imagenet50' else [])


def read_scores():
    frame=pd.concat([plots.spread_results(),pd.read_csv(ROOT/'transfer_extra.csv')],ignore_index=True)
    expected={(b,c,n) for b in NAMES for c in conditions(b) for n in cov.BUDGETS}
    index=['bank','condition','budget']
    if frame.duplicated(index).any() or set(map(tuple,frame[index].values))!=expected:
        raise ValueError('Unexpected bank, condition or budget in the transfer grid')
    if not frame.bank.map(RADII).eq(frame.radius).all():
        raise ValueError('Incorrect radius')
    first=frame.budget.isin(HORIZON)
    original=frame.bank.isin(plots.BANKS.values())
    complete=[*ARMS,*BASE,'probcover']
    for mask,cols in [(frame.budget.ge(100),complete),(first,['npc','strongest','all']),(first&original,['published'])]:
        if not frame.loc[mask,cols].apply(lambda x:x.between(0,100)).all().all():
            raise ValueError('Missing or invalid scores')
    frame['best3']=frame[[*BASE,'probcover']].max(axis=1,skipna=False)
    strongest=frame.best3.where(~original,frame[['best3','published']].max(axis=1,skipna=False))
    np.testing.assert_allclose(strongest[first],frame.strongest[first])
    np.testing.assert_allclose(np.maximum(strongest[first],frame.npc[first]),frame.loc[first,'all'])
    return frame


def read_mlp(frame):
    table=pd.read_csv(ROOT/'transfer_mlp.csv')
    keys=['bank','condition','budget']
    methods=[*BASE,PRIMARY]
    raw=frame[frame.condition.isin(['clean','cifar100n']) & frame.budget.isin(HORIZON)]
    long=raw.melt(id_vars=keys,value_vars=methods,var_name='method',value_name='source_nn')
    joined=table.merge(long,on=keys+['method'],validate='one_to_one')
    if (len(joined)!=len(table) or len(table)!=504 or not joined.seed.eq(0).all()
        or not joined.cpu_mlp.between(0,100).all() or not joined.membership_key.str.fullmatch('[0-9a-f]{64}').all()
        or not joined.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Missing paired CPU fit')
    np.testing.assert_allclose(joined.source_nn,joined.one_nn,atol=1e-5)
    return joined


def result(d):
    d=d.round(6)
    if len(d)!=14 or d.isna().any():
        raise ValueError('Each reported gain needs all 14 observations')
    return f'{int(d.gt(0).sum())}/14 ({d.mean():+.2f})'


def card(scores,case,method,mlp=False):
    rows=[]
    for b,label in NAMES.items():
        if case not in conditions(b):
            continue
        t=scores[scores.bank.eq(b)&scores.condition.eq(case)&scores.budget.isin(HORIZON)]
        if mlp:
            t=t.pivot(index='budget',columns='method',values='cpu_mlp')
            t['best3']=t[list(BASE)].max(axis=1,skipna=False)
        row={'Dataset and features':label,'Radius':RADII[b], 'Best of three':result(t[method]-t.best3)}
        if not mlp:
            row['All available']=result(t[method]-t['all'])
        for ref,name in BASE.items():
            row[name]=result(t[method]-t[ref])
        if not mlp:
            row['Netta’s NPC']=result(t[method]-t.npc)
            row['Published U']=result(t[method]-t.published) if b in plots.BANKS.values() else '—'
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(case):
    data=pd.read_csv(ROOT/'pool_results.csv')
    t=data[data.condition.eq(case)&data.method.eq(PRIMARY)].copy()
    if len(t)!=sum(case in conditions(b) for b in NAMES) or not t.bank.is_unique:
        raise ValueError('Missing pool check')
    st.subheader('Does it repeat on smaller training pools?',anchor=False)
    st.caption('Five random 80% subsets per bank. Rebuild the graph and both selections on each subset. '
               'Compare graph agreement with ProbCover on that same subset. The subsets overlap and use the same test set.')
    rows=[{'Dataset and features':NAMES[r.bank],'Positive pools':f'{r.positive_pools}/5',
           'Budget wins after averaging':f'{r.wins}/14','Mean gain (pp)':round(r.gain,2),
           'Range across pools (pp)':f'{r.minimum:+.2f} to {r.maximum:+.2f}'} for r in t.itertuples()]
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    if case in ('clean','cifar100n'):
        intervals=pd.read_csv(ROOT/'transfer_intervals.csv')
        st.subheader('Which step helped?',anchor=False)
        st.caption('1NN gain in pp for graph agreement over each control, with 95% intervals. '
                   '5,000 paired resamples of test images within class keep the 14 budgets together. '
                   'They exclude variability from tuning, new training pools and annotation draws.')
        out=[]
        for b,label in NAMES.items():
            if case not in conditions(b):continue
            p=intervals[intervals.bank.eq(b)&intervals.condition.eq(case)].set_index('reference')
            row={'Dataset and features':label}
            for k,name in [('plain','vs. ProbCover'),(SIMPLE,'Adding graph agreement'),('source','Starting at zero')]:
                r=p.loc[k]
                row[name]=f'{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]'
            out.append(row)
        st.dataframe(pd.DataFrame(out),hide_index=True,width='stretch')
    if case=='clean':
        st.subheader('How much does the radius matter?',anchor=False)
        st.caption('Compare the fixed rule with ProbCover at its best fixed clean test radius and then with the '
                   'highest ProbCover score across the radius grid at each budget. This second test favors ProbCover.')
        grid=pd.read_csv(ROOT/'transfer_radius.csv')
        out=[{'Dataset and features':NAMES[r.bank],'Radius':r.radius,'Best fixed radius':f'{r.wins}/14 ({r.gain:+.2f})',
              'Best at each budget':f'{r.max_by_budget_wins}/14 ({r.max_by_budget_gain:+.2f})'}
             for r in grid[grid.paired].itertuples()]
        st.dataframe(pd.DataFrame(out),width='stretch',hide_index=True)


def page(view):
    left,right=st.columns([1.3,1])
    label=left.selectbox('Dataset and feature bank',list(cov.BANKS),index=1,key='cov5_bank')
    b=cov.BANKS[label]
    case=right.selectbox('Noise condition',conditions(b),format_func=cov.ui.condition_name,key='cov5_case')
    frame=read_scores()
    selected=frame[frame.bank.eq(b)&frame.condition.eq(case)].sort_values('budget')
    cpu=read_mlp(frame) if case in ('clean','cifar100n') else None
    st.caption(f'ProbCover radius {RADII[b]:.2f}. Each image in the ball splits its vote among nearby groups. '
               'Graph agreement reduces the vote if the selected center poorly represents the image. '
               'Both default variants start from zero and keep all labels. NPC uses its own AUM filter and radius 0.65.')
    refs={**BASE,'npc':'Netta’s NPC'}
    if b in plots.BANKS.values():refs['published']=plots.HUMAN['released_uherding']
    if b=='byol':refs['probcover']='ProbCover · 0.65'
    variants=st.multiselect('1NN acquisition variants',list(ARMS),default=[PRIMARY,SIMPLE],
                             format_func=ARMS.get,key='cov5_variants')
    names={**refs,**{m:ARMS[m] for m in variants}}
    ref=None
    if view=='Accuracy vs. reference':
        options=BASE if cpu is not None else refs
        ref=st.selectbox('Reference',list(options),format_func=options.get,key='cov5_ref')
    curves,scorecard=st.tabs(['Learning curves','Scorecard'])
    with curves:
        if cpu is not None:
            slice_cpu=cpu[cpu.bank.eq(b)&cpu.condition.eq(case)]
            plots.draw(slice_cpu,{**BASE,PRIMARY:ARMS[PRIMARY]},{'MLP · 300 epochs on CPU':'cpu_mlp'},ref,'cov5_cpu')
            st.caption('Matched CPU fits cover graph agreement and three references at 100–1,400 labels.')
        else:
            st.caption('The synthetic noise grid has cosine 1NN scores only. Each rate uses one paired draw.')
        long=selected.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'cov5_nn',cov.BUDGETS)
        if selected[list(names)].isna().any().any():
            st.caption('Some reference runs stop early. Gaps are unmeasured.')
    with scorecard:
        st.subheader('Graph agreement · '+cov.ui.condition_name(case),anchor=False)
        st.caption('Strict wins over the 14 budgets from 100 to 1,400. Mean gain in pp appears in parentheses. '
                   'Best of three takes the highest score at each budget from MaxHerding, full-pool U-Herding and '
                   'ProbCover (both BYOL radii for 1NN). All available adds NPC and published U where measured. '
                   'The original three radii used clean test scores. MoCo and Barlow Twins used 0.65 fixed before transfer.')
        st.markdown('**Cosine 1NN**')
        st.dataframe(card(frame,case,PRIMARY),hide_index=True,width='stretch')
        if cpu is not None:
            st.markdown('**MLP · same training code, same device, one seed**')
            st.dataframe(card(cpu,case,PRIMARY,True),hide_index=True,width='stretch')
        with st.expander('Compare all six variants for '+label):
            q=selected[selected.budget.isin(HORIZON)]
            rows=[{'Variant':name, 'vs. ProbCover':result(q[m]-q.plain),
                   'Best of three':result(q[m]-q.best3),'All available':result(q[m]-q['all'])}
                  for m,name in ARMS.items()]
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        sensitivity(case)
