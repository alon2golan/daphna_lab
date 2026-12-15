"""Separate acquisition and classifier effects for the coverage experiments."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import noise_panel, transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

KEY=['bank','condition','budget']
INDEX=KEY+['method']
HASH=INDEX+['seed','annotation_sha256','membership_key']
MASS={'disagreement':noise_panel.ARMS['disagreement'],'coverage_first':'Coverage first',
      'mass_disagreement':'Discounted disagreement','mass_first':'Discounted coverage first',
      'mass_plain':'Discounted ProbCover','priority':'Disagreement as tiebreaker'}
MISSING={'missing_class':'Missing class','two_limit':'At most two observations'}
WEIGHTS={**MASS,**MISSING}
GRAPH={'disagreement':MASS['disagreement'],'raw_sum':'Raw features · class sum',
       'graph_unit':'Graph · normalized class sum','graph_sum':'Graph · class sum'}
PEER={'pc_typical':'ProbCover · typical','pc_fringe':'ProbCover · fringe',
      'warm_typical':'ProbCover · typical after 100','warm_fringe':'ProbCover · fringe after 100',
      'mh_typical':'MaxHerding · typical','mh_fringe':'MaxHerding · fringe'}
RANK={'mh_hit_rank':'MaxHerding · random win probability','mh_miss_rank':'MaxHerding · complement',
      'mh_relative_rank':'MaxHerding · relative rank weight'}
MLP={k:WEIGHTS[k] for k in ('disagreement','coverage_first','mass_disagreement','priority',*MISSING)}
for group in (WEIGHTS,PEER,GRAPH,RANK):
    for name,color,symbol in zip(group.values(),
            ['#006B52','#AB3F00','#6646A6','#218585','#907100','#D02C60','#0066BB','#6B4200'],
            ['diamond','square','triangle-up','star','cross','triangle-down','circle','square']):
        plots.STYLES[name]=(color,'solid',symbol)

def read(peer=False,graph=False,rank=False):
    base=study.read_scores()
    if peer or rank:
        base=base[base.bank.isin(noise_panel.MAIN)]
        raw=pd.read_csv(study.ROOT/('beat_random_raw.csv' if rank else 'advantage_raw.csv'))
        names=[*(RANK if rank else PEER),'fine_pc','maxherding']
    elif graph:
        raw=pd.read_csv(study.ROOT/'graph_vote_raw.csv')
        names=[*GRAPH,'fine_pc']
        anchor=pd.read_csv(study.ROOT/'support_mass_raw.csv')
        repeated=raw.merge(anchor,on=HASH,validate='one_to_one')
        if len(repeated)!=2*len(base) or not raw.radius.eq(raw.bank.map(study.FINE)).all():
            raise ValueError('Mismatched class vote controls')
        np.testing.assert_allclose(repeated.one_nn_x,repeated.one_nn_y,atol=1e-6)
    else:
        first=pd.read_csv(study.ROOT/'support_mass_raw.csv')
        other=pd.read_csv(study.ROOT/'represented_raw.csv')
        controls=first[first.method.isin(['fine_pc','disagreement'])]
        common=other.merge(controls,on=HASH,validate='one_to_one')
        if len(common)!=2*len(base) or len(other)!=4*len(base):
            raise ValueError('Coverage controls do not share the original labeled images')
        np.testing.assert_allclose(common.one_nn_x,common.one_nn_y,atol=1e-6)
        raw=pd.concat([first,other[other.method.isin(MISSING)]],ignore_index=True)
        names=[*WEIGHTS,'fine_pc']
        if not raw.radius.eq(raw.bank.map(study.FINE)).all():
            raise ValueError('Unexpected ProbCover radius')
    if (raw.duplicated(INDEX).any() or len(raw)!=len(base)*len(names) or set(raw.method)!=set(names)
            or not raw.one_nn.between(0,100).all() or not raw.seed.eq(0).all()
            or not raw.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
            or not raw.membership_key.str.fullmatch('[a-f0-9]{64}').all()):
        raise ValueError('Invalid acquisition grid')
    wide=raw.pivot(index=KEY,columns='method',values='one_nn')
    if wide.isna().any().any() or not wide.index.sort_values().equals(base.set_index(KEY).index.sort_values()):
        raise ValueError('Missing budget, feature or condition')
    for m in (['fine_pc','maxherding'] if peer or rank else ['fine_pc']):
        np.testing.assert_allclose(wide[m],base.set_index(KEY)[m].reindex(wide.index),atol=1e-6)
    return base.merge(wide[list(RANK if rank else PEER if peer else GRAPH if graph else WEIGHTS)],on=KEY,validate='one_to_one'),raw

def cpu_data(raw):
    original=noise_panel.cpu_data()
    new=pd.concat([pd.read_csv(study.ROOT/(tag+'_mlp.csv')) for tag in ('support_mass','represented')])
    check=new.merge(raw,on=HASH,validate='one_to_one')
    if len(new)!=210 or len(check)!=210 or not new.cpu_mlp.between(0,100).all():
        raise ValueError('Expected 210 new paired CPU evaluations')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    data=pd.concat([original[original.method.ne('smooth')],new],ignore_index=True)
    names=[*MLP,'fine_pc','maxherding','uherding']
    if (set(data.method)!=set(names) or data.duplicated(INDEX).any()
            or not data.groupby(KEY).size().eq(len(names)).all()
            or not data.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('MLP and acquisition histories do not align')
    return data

def result(d):
    d=d.round(6)
    if d.empty or d.isna().any():
        raise ValueError('Missing paired accuracy')
    return f'{int(d.gt(0).sum())}/{len(d)} ({d.mean():+.2f})'

def table(frame,methods):
    rows=[]
    for m,label in methods.items():
        parent='maxherding' if m.startswith('mh_') else 'fine_pc'
        row={'Rule':label,'Parent':plots.HUMAN.get(parent,'ProbCover')}
        for r,k in [(parent,'vs. parent'),('best3','Best of three'),('npc','NPC'),
                    ('all','With NPC and released U'),('combined','Also with Fermat')]:
            row[k]=result(frame[m]-frame[r])
        rows.append(row)
    return pd.DataFrame(rows)

def cpu_summary(data):
    rows=[]
    for label,conditions in [('Symmetric 20% and 50%',['sym20','sym50']),('CIFAR-100N · human',['cifar100n'])]:
        subset=data[data.condition.isin(conditions)]
        for m,name in MLP.items():
            row={'Labels':label,'Rule':name}
            for head,title in [('one_nn','1NN'),('cpu_mlp','MLP')]:
                w=subset.pivot(index=KEY,columns='method',values=head)
                row[title+' vs. ProbCover']=result(w[m]-w.fine_pc)
                row[title+' vs. best of three']=result(w[m]-w[['maxherding','fine_pc','uherding']].max(axis=1,skipna=False))
            rows.append(row)
    return pd.DataFrame(rows)

def diagnostic(data):
    audit=pd.read_csv(study.ROOT/'head_check.csv')
    pair=audit[audit.method.isin(['disagreement','fine_pc'])].merge(data,on=INDEX,validate='one_to_one')
    if len(pair)!=84:raise ValueError('Expected 42 matched diagnostic pairs')
    np.testing.assert_allclose(pair.one_nn_x,pair.one_nn_y,atol=1e-5)
    np.testing.assert_allclose(pair.mlp,pair.cpu_mlp,atol=1e-5)
    fields={'conflict':'Conflicting label nearby (%)','exposed':'Test images nearest to a wrong label (%)',
            'coverage':'Test images inside a ball (%)','one_nn_x':'1NN (%)','mlp':'MLP (%)'}
    d=pair.groupby(['condition','method'])[list(fields)].mean().round(2).reset_index()
    d['method']=d.method.map({'disagreement':MASS['disagreement'],'fine_pc':'ProbCover'})
    d['condition']=d.condition.map(cov.ui.condition_name)
    return d.rename(columns={**fields,'condition':'Labels','method':'Selection'})

def page(view):
    family=st.segmented_control('Comparison',['Target weights','Class votes','Peer advantage','MaxHerding rank','MLP check'],
                                default='Target weights',key='balance_family') or 'Target weights'
    peer=family=='Peer advantage'
    cpu=family=='MLP check'
    graph=family=='Class votes'
    rank=family=='MaxHerding rank'
    frame,raw=read(peer,graph,rank)
    left,right=st.columns([1.25,1])
    available=[k for k,v in cov.BANKS.items() if v in set(frame.bank)]
    bank=cov.BANKS[left.selectbox('Dataset and feature bank',available,key='balance_bank')]
    cases=[c for c in study.conditions(bank) if not cpu or c in ['sym20','sym50','cifar100n']]
    c=right.selectbox('Noise condition',cases,format_func=cov.ui.condition_name,key='balance_case')
    refs={'fine_pc':f'ProbCover · {study.FINE[bank]:.3f}','maxherding':'MaxHerding',
          'uherding':plots.HUMAN['uherding']}
    plots.STYLES[refs['fine_pc']]=plots.STYLES['ProbCover']
    if rank:refs={'maxherding':'MaxHerding',**refs}
    if not cpu:refs['npc']=plots.HUMAN['npc']
    arms=RANK if rank else PEER if peer else MLP if cpu else GRAPH if graph else WEIGHTS
    chosen=st.multiselect('Variants',list(arms),default=list(arms) if cpu or graph else list(arms)[:3],
                          format_func=arms.get,key='balance_curves_'+family)
    names={**refs,**{m:arms[m] for m in chosen}}
    ref=st.selectbox('Reference',list(refs),format_func=refs.get,key='balance_ref_'+family) if view=='Accuracy vs. reference' else None
    st.caption('Exploratory comparison. Each feature bank uses a radius from a clean test sweep. '
               'The same observed labels are used for shared images. Each condition has one draw.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    if cpu:
        data=cpu_data(raw)
        now=data[data.bank.eq(bank)&data.condition.eq(c)&data.method.isin(names)]
        with curves:
            st.caption('The 300-epoch CPU MLP and 1NN use the same selected images and labels. '
                       'Only 400, 800 and 1,400 labels were tested with both classifiers.')
            plots.draw(now,names,{'MLP':'cpu_mlp','Cosine 1NN':'one_nn'},ref,'balance_cpu',[400,800,1400])
        with card:
            st.subheader('Same selections, different classifiers',anchor=False)
            st.caption('Strict wins / paired checks (mean gain in pp). All five banks at symmetric 20% and 50%, '
                       'and all four CIFAR banks on human annotations. Each classifier has its own best of three.')
            st.dataframe(cpu_summary(data),hide_index=True,width='stretch')
            st.subheader('Why investigate repeated coverage?',anchor=False)
            st.caption('The original disagreement rule puts more conflicting annotations inside the same ball. '
                       'The clean labels used to measure errors here are available only after selection. '
                       'These associations do not establish a cause.')
            st.dataframe(diagnostic(data),hide_index=True,width='stretch')
        return
    t=frame[frame.bank.eq(bank)&frame.condition.eq(c)].sort_values('budget')
    with curves:
        st.caption(('MaxHerding keeps its first 100 images and full Gaussian kernel. Only the target weight changes.'
                    if rank else 'Typicality measures how well an image represents its 13 closest peers. Fringe uses the opposite weight.'
                    if peer else 'Only the provisional votes used in selection change. All four rules use original features for 1NN.'
                    if graph else 'All rules start with the same 100 ProbCover images. Only NPC filters labels with AUM.'))
        long=t.melt(id_vars=['budget'],value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'balance_nn',cov.BUDGETS)
        if t.npc.isna().any():st.caption('The NPC curve stops at the last available paired budget.')
    with card:
        st.subheader('Paired results at 100–1,400 labels',anchor=False)
        st.caption('Strict wins / checks (mean change in percentage points). Best of three uses MaxHerding, '
                   'full-pool U-Herding and ProbCover at the stronger of two fixed radii per checkpoint. '
                   'The last columns also include NPC, published U-Herding where available and then six Fermat controls.')
        st.dataframe(table(t[t.budget.isin(plots.HORIZON)],arms),hide_index=True,width='stretch')
        method=st.selectbox('Compare one rule across all settings',list(arms),format_func=arms.get,key='balance_rule_'+family)
        rows=[]
        for b,part in frame[frame.budget.isin(plots.HORIZON)].groupby('bank'):
            for prefix,label in [('clean','Clean'),('sym','Symmetric 20–50%'),('asym','Asymmetric 20–50%'),
                                 ('cifar100n','CIFAR-100N · human')]:
                group=part[part.condition.str.startswith(prefix)]
                if group.empty:continue
                one=table(group,{method:arms[method]}).iloc[0].drop('Rule').to_dict()
                rows.append({'Bank':study.NAMES[b],'Labels':label,**one})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        part=raw[raw.bank.eq(bank)&raw.condition.eq(c)&raw.method.eq(method)]
        st.dataframe(part[['budget','changed']].rename(columns={'budget':'Labels','changed':'Different images vs. parent'}),
                     hide_index=True,width='stretch')
