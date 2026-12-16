"""Follow one shared-vote rule across feature banks, radius choices and matched classifiers."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

KEY=['bank','condition','budget']
BASIS={'directed_scalar':'Shared votes · scalar discount','directed_ridge':'Shared votes · leverage',
       'directed':'Shared votes · unit weight'}
MORE={'directed_reverse':'Shared votes · reverse leverage','mutual':'Mutual · unit weight',
      'mutual_scalar':'Mutual · scalar discount','mutual_ridge':'Mutual · leverage',
      'mutual_reverse':'Mutual · reverse leverage','pc_ridge':'ProbCover · leverage',
      'pc_reverse':'ProbCover · reverse leverage'}
EXPERIMENTS={'Original radii':'anchor','Validation radii':'valid','Finer sweep':'fine',
             'Radius and weight':'radius_rules','Immediate checks':'checks','Target agreement':'targets',
             'Components':'parts','Paper checks':'papers','Smaller pools':'pools','MLP check':'mlp'}
RADIUS={'anchor':study.RADII,'fine':study.FINE,'valid':{**study.RADII,'byol':.625,'moco':.625}}
PRIMARY='directed_scalar'
for name,color,symbol in zip([*BASIS.values(),*MORE.values()],
          ['#08754B','#A94403','#6535AC','#208B98','#75435A','#B56503','#697900','#2D50B5','#815C05','#942866'],
          ['diamond','square','triangle-up','cross','star']*2):
    plots.STYLES[name]=(color,'solid',symbol)

def record(d):
    d=d.round(6)
    if not len(d) or d.isna().any():raise ValueError('Expected paired observations')
    return f'{d.gt(0).sum()}/{len(d)} ({d.mean():+.2f})'

def data(mode):
    base=study.read_scores()
    tag='direction' if mode=='fine' else 'direction_'+mode
    raw=pd.read_csv(study.ROOT/f'{tag}_raw.csv')
    methods=[*BASIS,'pc']+(list(MORE) if mode=='fine' else [])
    if (set(raw.method)!=set(methods) or len(raw)!=980*len(methods) or raw.duplicated(KEY+['method']).any()
            or not raw.one_nn.between(0,100).all() or not raw.seed.eq(0).all()
            or not raw.radius.eq(raw.bank.map(RADIUS[mode])).all()
            or not raw.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
            or not raw.membership_key.str.fullmatch('[0-9a-f]{64}').all()
            or not raw.changed.between(0,raw.budget-100).all()):
        raise ValueError('Unexpected set of shared-vote trials')
    wide=raw.pivot(index=KEY,columns='method',values='one_nn')
    q=base.merge(wide,on=KEY,validate='one_to_one')
    if len(q)!=980 or wide.isna().any().any():raise ValueError('Incomplete pairing')
    if mode=='valid':
        grid=pd.read_csv(study.ROOT/'scale_validation.csv')
        chosen=grid[grid.rule.eq('plain')&grid.chosen].set_index('bank').radius/1000
        if chosen.to_dict()!=RADIUS[mode]:raise ValueError('Mismatched validation choice')
    for m in ['plain','fine_pc']:
        same=q.bank.map(RADIUS[mode])
        mask=same.eq(q.bank.map(study.RADII if m=='plain' else study.FINE))
        np.testing.assert_allclose(q.pc[mask],q[m][mask],atol=1e-6)
    for ref in ['best3','all','combined']:
        q[ref]=q[[ref,'pc']].max(axis=1,skipna=False)
    return q,raw

def scored(q,methods):
    rows=[]
    for m in methods:
        parent='pc' if m in ['directed','mutual'] or m.startswith('pc_') else ('mutual' if m.startswith('mutual_') else 'directed')
        labels={**BASIS,**MORE,'pc':'ProbCover'}
        row={'Selection':labels[m],'Parent':labels[parent]}
        for k,title in [(parent,'Change vs. parent'),('pc','Matched PC'),('best3','Best of three'),
                        ('npc','NPC'),('all','With NPC and released U'),('combined','With Fermat too')]:
            row[title]=record(q[m]-q[k])
        rows.append(row)
    return pd.DataFrame(rows)

def across(q,c,m):
    rows=[]
    for b,title in study.NAMES.items():
        t=q[q.condition.eq(c)&q.bank.eq(b)&q.budget.isin(plots.HORIZON)]
        if b=='imagenet50' and c=='cifar100n':continue
        if len(t)!=14:raise ValueError('Each bank needs 14 comparisons')
        score=scored(t,[m]).iloc[0].drop(['Selection','Parent']).to_dict()
        rows.append({'Dataset and features':title,**score})
    return pd.DataFrame(rows)

def intervals(q,c,m):
    tab=pd.read_csv(study.ROOT/'direction_intervals.csv')
    if len(tab)!=54 or not tab.lower.le(tab.upper).all():raise ValueError('Interval data incomplete')
    out=[]
    for row in tab[tab.condition.eq(c)&tab.method.eq(m)].itertuples():
        t=q[q.bank.eq(row.bank)&q.condition.eq(c)&q.budget.isin(plots.HORIZON)]
        assert len(t)==14
        np.testing.assert_allclose(row.gain,(t[m]-t[row.reference]).mean(),atol=1e-5)
        out.append({'Dataset and features':study.NAMES[row.bank],
                    'Reference':{'best3':'Best of three','directed':BASIS['directed'],'pc':'Matched ProbCover'}[row.reference],
                    'Gain (pp)':round(row.gain,3),'95% interval (pp)':f'[{row.lower:+.2f}, {row.upper:+.2f}]',
                    'Test images':row.images})
    return pd.DataFrame(out)

def cpu():
    df=pd.read_csv(study.ROOT/'direction_mlp.csv')
    expected={*BASIS,'fine_directed','fine_directed_ridge','pc','fine_pc','maxherding','uherding'}
    cases={(b,c,n) for b in study.NAMES for c in study.conditions(b) if c in ['clean','cifar100n'] for n in plots.HORIZON}
    if (set(df.method)!=expected or len(df)!=len(expected)*len(cases) or df.duplicated(KEY+['method']).any()
        or set(map(tuple,df[KEY].values))!=cases or not df.seed.eq(0).all()
        or not df.one_nn.between(0,100).all() or not df.cpu_mlp.between(0,100).all()
        or not df.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Expected all 126 matched CPU checkpoints with both classifiers')
    for tag,rename in [('direction_anchor',{}),('direction',{'directed':'fine_directed','directed_ridge':'fine_directed_ridge','pc':'fine_pc'})]:
        raw=pd.read_csv(study.ROOT/(tag+'_raw.csv'))
        raw=raw[raw.method.isin(rename or [*BASIS,'pc'])].replace({'method':rename})
        pairs=df.merge(raw,on=KEY+['method','seed','membership_key','annotation_sha256'],validate='one_to_one')
        if len(pairs)!=len(cases)*(len(rename) if rename else 4):
            raise ValueError('Selected images and MLP inputs differ')
        np.testing.assert_allclose(pairs.one_nn_x,pairs.one_nn_y,atol=1e-6)
    return df

def cpu_table(df,c,m):
    rows=[]
    for b,title in study.NAMES.items():
        now=df[df.bank.eq(b)&df.condition.eq(c)]
        if b=='imagenet50' and c=='cifar100n':continue
        row={'Dataset and features':title}
        parent={'directed':'pc','fine_directed':'fine_pc','fine_directed_ridge':'fine_directed'}.get(m,'directed')
        for k,head in [('one_nn','1NN'),('cpu_mlp','MLP')]:
            w=now.pivot(index='budget',columns='method',values=k)
            top=w[['maxherding','uherding','pc','fine_pc']].max(axis=1,skipna=False)
            row[head+' vs. parent']=record(w[m]-w[parent])
            row[head+' vs. best of three']=record(w[m]-top)
        rows.append(row)
    return pd.DataFrame(rows)

def pools():
    df=pd.read_csv(study.ROOT/'direction_pool_raw.csv')
    base=['anchor_pc','fine_pc','directed',PRIMARY]
    expected={(b,c,n) for b in study.NAMES for c in study.conditions(b) for n in plots.HORIZON}
    if (len(df)!=3430 or df.duplicated(KEY+['pool_seed']).any() or set(df.pool_seed)!=set(range(101,106))
          or set(map(tuple,df[KEY].values))!=expected or not df[base].apply(lambda x:x.between(0,100)).all().all()):
        raise ValueError('Expected five complete 80% pool replays')
    df['stronger_pc']=df[['anchor_pc','fine_pc']].max(axis=1)
    return df

def pool_table(df,c):
    out=[]
    for b,d in df[df.condition.eq(c)].groupby('bank'):
        row={'Dataset and features':study.NAMES[b]}
        for k,name in [('directed','Unit votes'),('anchor_pc','Matched PC'),('stronger_pc','Stronger PC')]:
            delta=d[PRIMARY]-d[k]
            score=delta.groupby(d.budget).mean()
            row[name]=record(score)
            if k=='stronger_pc':
                change=delta.groupby(d.pool_seed).mean().round(6)
                row['Positive pools vs. stronger PC']=f'{change.gt(0).sum()}/5'
                row['Pool range (pp)']=f'{change.min():+.2f} to {change.max():+.2f}'
        out.append(row)
    return pd.DataFrame(out)

def reference(view,refs,mode):
    if view!='Accuracy vs. reference':return None
    return st.selectbox('Reference',list(refs),format_func=refs.get,key='direction_ref_'+mode)

def pc_style(r):
    label=f'ProbCover · {r:.3f}'
    plots.STYLES[label]=plots.STYLES['ProbCover']
    return label

def extra_pc(b):
    if study.FINE[b]==study.RADII[b]:return {}
    name=f'ProbCover · {study.FINE[b]:.3f}'
    plots.STYLES[name]=('#8E6D04','solid','triangle-down')
    return {'fine_pc':name}

PAPER_BANKS=['byol','simclr','imagenet50']
KERNELS={'pc':('ProbCover','pc_scalar'),'mh':('MaxHerding','mh_scalar'),
         'agreement':('Ball × agreement','agreement_scalar'),'split':('Shared votes without agreement','split_scalar'),
         'directed':('Shared votes',PRIMARY)}

def paper_data():
    anchor,raw=data('anchor')
    scores=pd.read_csv(study.ROOT/'direction_papers.csv')
    key=KEY+['seed','annotation_sha256']
    match=scores.merge(raw[raw.method.eq(PRIMARY)][key],on=key,validate='many_to_one')
    if (len(scores)!=812 or len(match)!=len(scores) or not scores.one_nn.between(0,100).all()
            or set(scores.method)!={'typiclust','pc_calibrated'}):
        raise ValueError('Unexpected paper comparison')
    expected=anchor[anchor.bank.isin(PAPER_BANKS)&anchor.budget.isin(plots.HORIZON)]
    t=expected.merge(scores.pivot(index=KEY,columns='method',values='one_nn'),on=KEY,validate='one_to_one')
    if len(t)!=len(expected) or t[['typiclust','pc_calibrated','published','combined']].isna().any().any():
        raise ValueError('Missing published reference')
    t['extended']=t[['combined','typiclust','pc_calibrated']].max(axis=1,skipna=False)
    return t

LOCAL={'local_count':'Ball count','local_average':'Average count','local_total':'Total credit'}
for name,color in zip(LOCAL.values(),['#BD4637','#067994','#9B650B']):
    plots.STYLES[name]=(color,'solid','triangle-up')

def parts_data():
    anchor,raw=data('anchor')
    extra=pd.read_csv(study.ROOT/'direction_parts_raw.csv')
    key=KEY+['seed','annotation_sha256']
    match=extra.merge(raw[raw.method.eq(PRIMARY)][key],on=key,validate='many_to_one')
    if len(extra)!=7040 or len(match)!=len(extra) or not extra.one_nn.between(0,100).all():
        raise ValueError('Unpaired component scores')
    wide=extra.pivot(index=KEY,columns='method',values='one_nn')
    q=anchor.merge(wide.drop(columns='pc'),on=KEY,validate='one_to_one')
    if len(q)!=980:raise ValueError('Unexpected parent check')
    for k,(_,m) in KERNELS.items():
        complete=q.bank.isin(PAPER_BANKS) if k=='mh' else pd.Series(True,index=q.index)
        if q.loc[complete,[k,m]].isna().any().any() or q.loc[~complete,[k,m]].notna().any().any():
            raise ValueError('Incomplete comparison within a kernel')
        np.testing.assert_allclose(q.loc[q.budget.eq(100)&complete,k],q.loc[q.budget.eq(100)&complete,m],atol=1e-6)
    local=pd.read_csv(study.ROOT/'direction_local_raw.csv')
    same=local.merge(extra,on=key+['membership_key','method'],validate='one_to_one')
    if (len(local)!=4900 or len(same)!=1960 or set(local.method)!={'split','split_scalar',*LOCAL}
            or not local.one_nn.between(0,100).all() or not local.radius.eq(local.bank.map(study.RADII)).all()
            or not local.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Unmatched local count experiment')
    np.testing.assert_allclose(same.one_nn_x,same.one_nn_y,atol=1e-6)
    widths=local.pivot(index=KEY,columns='method',values='one_nn')
    if len(widths)!=980 or widths.isna().any().any():raise ValueError('Missing local comparison')
    return q.merge(widths[list(LOCAL)],on=KEY,validate='one_to_one')

def parts_table(t,b):
    rows=[]
    for k,(title,m) in KERNELS.items():
        if k=='mh' and b not in PAPER_BANKS:continue
        rows.append({'Kernel':title,'Unit weight (%)':round(t[k].mean(),2),
                     'Scalar weight (%)':round(t[m].mean(),2),'vs. same kernel':record(t[m]-t[k]),
                     'vs. best of three':record(t[m]-t.best3)})
    return pd.DataFrame(rows)

def part_view(view,b,c,curves,card):
    q=parts_data()
    choices=[m for m in KERNELS if m!='mh' or b in PAPER_BANKS]
    k=st.selectbox('Coverage kernel',choices,index=len(choices)-1,
                   format_func=lambda name:KERNELS[name][0],key='dir_parent')
    title,m=KERNELS[k]
    name=title+' · unit weight'
    weighted=title+' · scalar discount'
    plots.STYLES[name]=('#80838A' if k=='mh' else '#6535AC','solid','square')
    plots.STYLES[weighted]=('#08754B','solid','diamond')
    refs={k:name}
    if k!='mh':refs['maxherding']='MaxHerding'
    if k!='pc':refs['pc']=pc_style(study.RADII[b])
    refs['uherding']=plots.HUMAN['uherding']
    names={**refs,m:weighted}
    if k=='split':names.update(LOCAL)
    t=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    with curves:
        ref=reference(view,refs,'parts')
        st.caption('Only the target weight changes within the selected pair. Each pair keeps its own first 100 images. '
                   'The Gaussian comparison covers CIFAR BYOL, SimCLR and ImageNet50.')
        df=t.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(df,names,{'Cosine 1NN':'one_nn'},ref,'dirparts',cov.BUDGETS)
    with card:
        st.caption('100–1,400 labels. Strict wins / budgets (mean gain in percentage points). The first 100 tie by design.')
        small=t[t.budget.isin(plots.HORIZON)]
        st.dataframe(parts_table(small,b),hide_index=True,width='stretch')
        if k=='split':
            st.dataframe(pd.DataFrame([{'Simplification':name,'vs. same kernel':record(small[arm]-small.split),
                           'vs. scalar discount':record(small[arm]-small.split_scalar),
                           'vs. best of three':record(small[arm]-small.best3)}
                          for arm,name in LOCAL.items()]),hide_index=True,width='stretch')
        rows=[]
        for bank,s in q[q.condition.eq(c)&q.budget.isin(plots.HORIZON)].groupby('bank'):
            if k=='mh' and bank not in PAPER_BANKS:continue
            rows.append({'Bank':study.NAMES[bank],'vs. same kernel':record(s[m]-s[k]),
                         'vs. best of three':record(s[m]-s.best3)})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')

def paper_view(view,b,c,curves,card):
    q=paper_data()
    t=q[q.condition.eq(c)&q.bank.eq(b)].sort_values('budget')
    refs={'pc':pc_style(study.RADII[b]),**extra_pc(b),'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding'],
          'published':plots.HUMAN['released_uherding'],'npc':plots.HUMAN['npc'],
          'typiclust':'TypiClust','pc_calibrated':'ProbCover · calibrated'}
    plots.STYLES['TypiClust']=('#9B4066','solid','star')
    plots.STYLES['ProbCover · calibrated']=('#733E20','solid','triangle-up')
    names={**refs,PRIMARY:BASIS[PRIMARY]}
    with curves:
        ref=reference(view,refs,'papers')
        st.caption('The paper comparisons cover the three banks with verified selections. Published U-Herding uses the authors’ adaptive bandwidth and candidate subsampling. '
                   'The lab U-Herding curve uses the full pool. The calibrated ProbCover uses the prior 95% purity criterion.')
        long=t.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'dirpapers')
    with card:
        st.caption('Scalar discount at the original shared-vote radius. Strict wins / budgets (mean change in percentage points). '
                   'The last row uses the highest accuracy among the plotted references, the original PC radius, and six Fermat controls per budget.')
        rows=[]
        for key,label in [*refs.items(),('combined','Main references and Fermat'),('extended','All controls')]:
            rows.append({'Reference':label,'Mean (%)':round(t[key].mean(),2),'vs. reference':record(t[PRIMARY]-t[key])})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        table=[{'Bank':study.NAMES[bank],'vs. best of three':record(g[PRIMARY]-g.best3),
                'vs. published U':record(g[PRIMARY]-g.published),'vs. all controls':record(g[PRIMARY]-g.extended)}
               for bank,g in q[q.condition.eq(c)].groupby('bank')]
        st.dataframe(pd.DataFrame(table),hide_index=True,width='stretch')


def page(view):
    family=st.segmented_control('Comparison',list(EXPERIMENTS),default='Original radii',
                                key='dir_family') or 'Original radii'
    mode=EXPERIMENTS[family]
    left,right=st.columns([1.25,1])
    banks=[label for label,bank in cov.BANKS.items() if mode!='papers' or bank in PAPER_BANKS]
    b=cov.BANKS[left.selectbox('Dataset and feature bank',banks,key='dir_bank')]
    opts=[c for c in study.conditions(b) if mode!='mlp' or c in ['clean','cifar100n']]
    c=right.selectbox('Noise condition',opts,format_func=cov.ui.condition_name,key='dir_case')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    label='Strict wins / paired budgets (average gain in percentage points). Ties count in the denominator.'
    if mode=='targets':
        from vast_herding_dashboard_20261120 import target_panel
        return target_panel.page(view,b,c,curves,card)
    if mode in ('radius_rules','checks'):
        from vast_herding_dashboard_20261120 import training_radius_panel as radius
        render=radius.panel if mode=='radius_rules' else radius.checks
        return render(view,b,c,curves,card)
    if mode=='parts':
        return part_view(view,b,c,curves,card)
    if mode=='papers':
        return paper_view(view,b,c,curves,card)
    if mode=='pools':
        df=pools()
        part=df[df.bank.eq(b)&df.condition.eq(c)]
        refs={'anchor_pc':pc_style(study.RADII[b]),**extra_pc(b),'directed':BASIS['directed']}
        names={**refs,PRIMARY:BASIS[PRIMARY]}
        with curves:
            ref=reference(view,refs,mode)
            st.caption('Mean across five overlapping 80% subsets. Every curve uses the same subsets. '
                       'The graph and all orders were rebuilt within each pool.')
            d=part.groupby('budget')[list(names)].mean().reset_index().melt(id_vars='budget',var_name='method',value_name='one_nn')
            plots.draw(d,names,{'Cosine 1NN':'one_nn'},ref,'direction_pool')
        with card:
            st.caption(label+' Stronger PC uses the higher of both fixed ProbCover scores per subset and budget. '
                       'Average the five paired differences before counting budget wins. No full-pool reference enters this check.')
            st.dataframe(pool_table(df,c),hide_index=True,width='stretch')
        return
    if mode=='mlp':
        df=cpu()
        part=df[df.bank.eq(b)&df.condition.eq(c)]
        refs={'pc':pc_style(study.RADII[b]),**extra_pc(b),'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding']}
        methods={**BASIS}
        if study.FINE[b]!=study.RADII[b]:
            methods.update({'fine_directed':'Finer radius · unit weight','fine_directed_ridge':'Finer radius · leverage'})
            plots.STYLES[methods['fine_directed']]=('#AD2D62','solid','square')
            plots.STYLES[methods['fine_directed_ridge']]=('#227E7D','solid','diamond')
        with curves:
            ref=reference(view,{**refs,'directed':BASIS['directed']},mode)
            names={**refs,**methods}
            st.caption('All annotations retained. Same selected images for 1NN and the 300-epoch MLP. '
                       'The CPU check covers 100–1,400 labels on clean data and the fixed human labels.')
            plots.draw(part[part.method.isin(names)],names,{'MLP':'cpu_mlp','Cosine 1NN':'one_nn'},ref,'direction_mlp')
        with card:
            st.caption(label+' Each classifier compares against its own highest result among MaxHerding, full-pool U-Herding and both fixed ProbCover radii.')
            method=st.selectbox('Selection rule',list(methods),format_func=methods.get,key='dir_head_rule')
            st.dataframe(cpu_table(df,c,method),hide_index=True,width='stretch')
        return
    q,raw=data(mode)
    t=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    options={**BASIS,**(MORE if mode=='fine' else {})}
    refs={'pc':pc_style(RADIUS[mode][b]),'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding'],'npc':plots.HUMAN['npc']}
    if mode=='anchor':refs.update(extra_pc(b))
    if mode=='valid' and RADIUS[mode][b]!=study.FINE[b]:
        name=f'ProbCover · {study.FINE[b]:.3f}'
        plots.STYLES[name]=('#8E6D04','solid','triangle-down')
        refs['fine_pc']=name
    with curves:
        chosen=st.multiselect('Variants',list(options),default=list(BASIS),format_func=options.get,key='dir_arms_'+mode)
        selected={m:options[m] for m in chosen}
        ref=reference(view,{**refs,**selected},mode)
        names={**refs,**selected}
        st.caption({'anchor':'Original fixed shared-vote radii. The finer ProbCover curve is also shown when its radius differs.',
                    'valid':'All selectors using a ball take the prior ProbCover validation choice. The validation labels are extra supervision.',
                    'fine':'Shared votes and ProbCover use the radius from the finer clean test sweep. The two changes are MoCo and ImageNet50.'}[mode]
                   +' The radius comparisons are exploratory. NPC uses AUM to filter its labels.')
        long=t.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'direction_full',cov.BUDGETS)
        if t.npc.isna().any():st.caption('NPC stops at its last paired budget. No points were extrapolated.')
    with card:
        st.subheader('Paired results at 100–1,400 labels',anchor=False)
        st.caption(label+' Best of three takes the highest of MaxHerding, full-pool U-Herding and the fixed ProbCover controls '
                   'at each budget. The last columns add NPC, published U-Herding where available, then six Fermat controls.')
        st.dataframe(scored(t[t.budget.isin(plots.HORIZON)],options),hide_index=True,width='stretch')
        m=st.selectbox('One selection rule across all feature banks',list(options),format_func=options.get,key='dir_rule_'+mode)
        st.dataframe(across(q,c,m),hide_index=True,width='stretch')
        if mode=='anchor' and c in ['clean','cifar100n'] and m in ['directed_ridge','directed_scalar']:
            st.subheader('Test-image uncertainty',anchor=False)
            st.caption('95% paired bootstrap intervals from 5,000 resamples within test classes. Each image keeps all 14 budget outcomes together. '
                       'These intervals condition on the recorded orders and references. They exclude variation from changing the pool or searching over methods.')
            st.dataframe(intervals(q,c,m),hide_index=True,width='stretch')
        d=raw[raw.method.eq(m)&raw.bank.eq(b)&raw.condition.eq(c)].sort_values('budget')
        with st.expander('How many images changed?'):
            st.dataframe(d[['budget','changed']].rename(columns={'budget':'Labels','changed':'Different images vs. parent'}),
                         hide_index=True,width='stretch')
