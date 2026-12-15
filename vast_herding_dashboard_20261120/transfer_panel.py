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
MUTUAL = 'mutual_source'
ARMS[MUTUAL]='Shared votes · mutual neighbors'
FERMAT={f'fermat{p}{suffix}':f'Fermat · p={p}{label}' for p in (2,3,5)
        for suffix,label in [('', ''),('_self',' + self')]}
LINKS={f'{order}_{name}':f'{style} · {mode}' for order,style in
       [('mutual','Mutual'),('forward','Outgoing'),('either','Either direction')]
       for name,mode in [('spread','no graph'),('source','graph agreement')]}
LINKS.pop(MUTUAL)
PATHS={f'path{p}_{m}':f'Path p={p} · {mode}' for p in (2,3)
       for m,mode in [('spread','no graph'),('source','agreement')]}
FIRST={f'first{p}_{m}':f'Start p={p} · {mode}' for p in (3,5)
       for m,mode in [('plain','ProbCover'),('spread','no graph'),('source','agreement')]}
ADDITIONAL={**FERMAT,**LINKS,**PATHS,**FIRST}
plots.STYLES[ARMS[MUTUAL]]=('#C13542','solid','diamond')
for j,name in enumerate(ADDITIONAL.values()):
    color=['#674400','#2D739D','#9D3180','#394485','#78951F','#B84B17','#097D87'][j%7]
    plots.STYLES[name]=(color,'solid',['star','square','circle'][j//7])
BASE = {'plain':'ProbCover', 'maxherding':'MaxHerding', 'uherding':plots.HUMAN['uherding']}
NAMES = {v:k for k,v in cov.BANKS.items()}
RADII = {'byol':.60, 'simclr':.65, 'barlow':.65, 'moco':.65, 'imagenet50':.85}


FINE={**RADII,'moco':.625,'imagenet50':.825}


def controls(b):
    names=BASE.copy()
    if FINE[b]!=RADII[b]:
        names['plain']=f'ProbCover · {RADII[b]:.2f}'
        names['fine_pc']=f'ProbCover · {FINE[b]:.3f}'
        plots.STYLES[names['plain']]=plots.STYLES['ProbCover']
        plots.STYLES[names['fine_pc']]=('#8C611F','solid','triangle-down')
    return names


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
    complete=[*[m for m in ARMS if m!=MUTUAL],*BASE,'probcover']
    for mask,cols in [(frame.budget.ge(100),complete),(first,['npc','strongest','all']),(first&original,['published'])]:
        if not frame.loc[mask,cols].apply(lambda x:x.between(0,100)).all().all():
            raise ValueError('Missing or invalid scores')
    frame['best3']=frame[[*BASE,'probcover']].max(axis=1,skipna=False)
    strongest=frame.best3.where(~original,frame[['best3','published']].max(axis=1,skipna=False))
    np.testing.assert_allclose(strongest[first],frame.strongest[first])
    np.testing.assert_allclose(np.maximum(strongest[first],frame.npc[first]),frame.loc[first,'all'])
    graph=pd.read_csv(ROOT/'fermat_grid.csv')
    keys=index+['radius']
    frame=frame.merge(graph,on=keys,validate='one_to_one')
    if (len(frame)!=len(expected) or len(graph)!=len(expected)
        or not frame[[MUTUAL,*ADDITIONAL]].apply(lambda x:x.between(0,100)).all().all()):
        raise ValueError('Missing graph comparison')
    frame['paths']=frame[list(FERMAT)].max(axis=1,skipna=False)
    frame['combined']=frame[['all','paths']].max(axis=1,skipna=False)
    peers=pd.read_csv(ROOT/'peer_grid.csv')
    frame=frame.merge(peers,on=keys,validate='one_to_one').copy()
    if len(frame)!=len(expected) or not frame.bank.map(FINE).eq(frame.fine_radius).all():
        raise ValueError('Unmatched radius grid')
    if not frame.fine_pc.between(0,100).all():
        raise ValueError('Missing stronger reference')
    for col in ['best3','all','combined']:
        frame['prior_'+col]=frame[col]
        frame[col]=frame[[col,'fine_pc']].max(axis=1,skipna=False)
    return frame


def read_mlp(frame):
    table=pd.concat([pd.read_csv(ROOT/'transfer_mlp.csv'),pd.read_csv(ROOT/'mutual_mlp.csv'),pd.read_csv(ROOT/'fine_mlp.csv')])
    keys=['bank','condition','budget']
    methods=[*BASE,PRIMARY,MUTUAL,'fine_pc']
    raw=frame[frame.condition.isin(['clean','cifar100n']) & frame.budget.isin(HORIZON)]
    long=raw.melt(id_vars=keys,value_vars=methods,var_name='method',value_name='source_nn')
    long=long[long.method.ne('fine_pc') | long.bank.isin(['moco','imagenet50'])]
    joined=table.merge(long,on=keys+['method'],validate='one_to_one')
    if (len(joined)!=len(table) or len(table)!=672 or len(long)!=672 or not joined.seed.eq(0).all()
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
            t['prior_best3']=t[list(BASE)].max(axis=1,skipna=False)
            t['best3']=t[list(controls(b))].max(axis=1,skipna=False)
            if 'fine_pc' not in t:t['fine_pc']=t.plain
        row={'Dataset and features':label, 'Best of three':result(t[method]-t.best3),
             'Before finer sweep':result(t[method]-t.prior_best3)}
        if not mlp:
            row['With NPC and published U¹']=result(t[method]-t['all'])
            row['Also with Fermat']=result(t[method]-t.combined)
        row['Matched radius']=RADII[b]
        row['Updated radius']=FINE[b]
        row['Updated ProbCover']=result(t[method]-t.fine_pc)
        for ref,name in BASE.items():
            row['Matched ProbCover' if ref=='plain' else name]=result(t[method]-t[ref])
        if not mlp:
            row['Netta’s NPC']=result(t[method]-t.npc)
            row['Published U']=result(t[method]-t.published) if b in plots.BANKS.values() else '—'
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(case,method):
    data=pd.read_csv(ROOT/('pool_results.csv' if method==PRIMARY else 'mutpool_results.csv'))
    t=data[data.condition.eq(case)&data.method.eq(method)].copy()
    if len(t)!=sum(case in conditions(b) for b in NAMES) or not t.bank.is_unique:
        raise ValueError('Missing pool check')
    st.subheader('Does it repeat on smaller training pools?',anchor=False)
    st.caption('Five random 80% subsets per bank. Rebuild the graph and both selections on each subset. '
               'Compare the selected rule with ProbCover on that same subset. The subsets overlap and use the same test set.')
    rows=[{'Dataset and features':NAMES[r.bank],'Positive pools':f'{r.positive_pools}/5',
           'Budget wins after averaging':f'{r.wins}/14','Mean gain (pp)':round(r.gain,2),
           'Range across pools (pp)':f'{r.minimum:+.2f} to {r.maximum:+.2f}'} for r in t.itertuples()]
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    if case in ('clean','cifar100n'):
        intervals=pd.read_csv(ROOT/('transfer_intervals.csv' if method==PRIMARY else 'mutual_intervals.csv'))
        st.subheader('Which step helped?',anchor=False)
        st.caption('1NN gain in pp for the selected method over each control, with 95% intervals. '
                   '5,000 paired resamples of test images within class keep the 14 budgets together. '
                   'They exclude variability from tuning, new training pools and annotation draws.')
        out=[]
        for b,label in NAMES.items():
            if case not in conditions(b):continue
            p=intervals[intervals.bank.eq(b)&intervals.condition.eq(case)].set_index('reference')
            row={'Dataset and features':label}
            steps=[('plain','vs. ProbCover')]
            if method==PRIMARY:
                steps.extend([(SIMPLE,'Adding graph agreement'),('source','Starting at zero')])
            else:
                steps.extend([('mutual_spread','Adding graph agreement'),(PRIMARY,'Requiring mutual neighbors')])
            for k,name in steps:
                r=p.loc[k]
                row[name]=f'{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]'
            out.append(row)
        st.dataframe(pd.DataFrame(out),hide_index=True,width='stretch')
    if case=='clean' and method==PRIMARY:
        st.subheader('Original radius sweep · before adding intermediate values',anchor=False)
        st.caption('For the full sweep including new radii, choose Radius checks. This older sweep compares the rule with '
                   'the best fixed radius and with the highest ProbCover score at each budget.')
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
    st.caption(f'Matched ProbCover radius {RADII[b]:.2f}. Each image in the ball splits its vote among nearby groups. '
               'Graph agreement reduces the vote if the selected center poorly represents the image. '
               'The mutual rule requires both images to list each other. All three default variants start from zero. NPC uses its own AUM filter and radius 0.65.')
    base=controls(b)
    refs={**base,'npc':'Netta’s NPC'}
    if b in plots.BANKS.values():refs['published']=plots.HUMAN['released_uherding']
    if b=='byol':refs['probcover']='ProbCover · 0.65'
    variants=st.multiselect('1NN acquisition variants',list(ARMS),default=[PRIMARY,MUTUAL,SIMPLE],
                             format_func=ARMS.get,key='cov5_variants')
    with st.expander('Fermat ProbCover and other graph controls'):
        st.caption('Fermat uses shortest paths through nearby images. Choose one or more controls to add to 1NN. '
                   'The + self versions also count each center in its own ball, matching our ProbCover implementation.')
        extra=st.multiselect('Additional 1NN curves',list(ADDITIONAL),format_func=ADDITIONAL.get,key='cov5_extra')
    names={**refs,**{m:ARMS[m] for m in variants},**{m:ADDITIONAL[m] for m in extra}}
    ref=None
    if view=='Accuracy vs. reference':
        options=base if cpu is not None else refs
        ref=st.selectbox('Reference',list(options),format_func=options.get,key='cov5_ref')
    curves,scorecard=st.tabs(['Learning curves','Scorecard'])
    with curves:
        if cpu is not None:
            slice_cpu=cpu[cpu.bank.eq(b)&cpu.condition.eq(case)]
            plots.draw(slice_cpu,{**base,PRIMARY:ARMS[PRIMARY],MUTUAL:ARMS[MUTUAL]},{'MLP · 300 epochs on CPU':'cpu_mlp'},ref,'cov5_cpu')
            st.caption('Matched CPU fits cover both graph rules and three references at 100–1,400 labels.')
        else:
            st.caption('The synthetic noise grid has cosine 1NN scores only. Each rate uses one paired draw.')
        long=selected.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'cov5_nn',cov.BUDGETS)
        if selected[list(names)].isna().any().any():
            st.caption('Some reference runs stop early. Gaps are unmeasured.')
    with scorecard:
        st.subheader('Paired results · '+cov.ui.condition_name(case),anchor=False)
        choice=st.radio('Scorecard method',[PRIMARY,MUTUAL],format_func=ARMS.get,horizontal=True,key='cov5_score')
        st.caption('Strict wins over the 14 budgets from 100 to 1,400. Mean gain in pp appears in parentheses. '
                   'Best of three takes the highest score at each budget from MaxHerding, full-pool U-Herding and '
                   'ProbCover, including the additional 0.625 MoCo and 0.825 ImageNet50 runs and both BYOL radii for 1NN. '
                   'Before finer sweep omits the two new runs. ¹ Add NPC and published U where measured. '
                   'The next column also includes all six Fermat runs. Each comparison takes the best reference again at every budget. '
                   'The finer sweep chose one fixed radius per bank on the clean test set. These are exploratory comparisons.')
        st.markdown('**Cosine 1NN**')
        st.dataframe(card(frame,case,choice),hide_index=True,width='stretch')
        if cpu is not None:
            st.markdown('**MLP · same training code, same device, one seed**')
            st.dataframe(card(cpu,case,choice,True),hide_index=True,width='stretch')
        with st.expander('All graph controls for '+label):
            st.caption('Fermat uses three exponents with two self-coverage conventions. '
                       'The first column compares every method to the same Euclidean ProbCover. '
                       'The final column adds all six graph controls to the original references.')

            q=selected[selected.budget.isin(HORIZON)]
            rows=[{'Variant':name, 'vs. ProbCover':result(q[m]-q.plain),
                   'Best of three':result(q[m]-q.best3),'With NPC and published U¹':result(q[m]-q['all']),
                   'Also with Fermat':result(q[m]-q.combined)}
                  for m,name in {**ARMS,**ADDITIONAL}.items()]
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        sensitivity(case,choice)
