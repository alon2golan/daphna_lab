"""Follow-up panels for the isolated CovHerding ablation page."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import subprocess

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import covherding as cov

ROOT=cov.STUDY
HORIZON=cov.BUDGETS[:14]
BANKS={label:b for label,b in cov.BANKS.items() if b in ("byol","simclr","imagenet50")}
CANDIDATE='pc_closer_every_decay'
CANDIDATES=(CANDIDATE,'pc_switch_cover')
HUMAN={'probcover':'ProbCover','maxherding':'MaxHerding','uherding':'U-Herding · full pool',
       'released_uherding':'U-Herding · published','npc':'Netta’s NPC',
       CANDIDATE:'Closer only · diminishing votes','pc_switch_cover':'Predicted change · raw + coverage'}
NPC={'unit':'Netta’s NPC','discount':'NPC · rejected centers'}
STYLES={**cov.STYLES,HUMAN['pc_switch_cover']:('#2675cf','solid','square'),HUMAN["uherding"]:cov.STYLES["U-Herding"],HUMAN["released_uherding"]:("#803eb7","solid","circle"),
        HUMAN[CANDIDATE]:("#007656","solid","triangle-up"),NPC['discount']:("#007656","solid","triangle-up")}
NPC_SCORES=ROOT/'npc_pairs.csv'


def draw(data, names, metrics, ref, prefix, budgets=HORIZON):
    points=data.copy()
    points['method']=points.method.map(names)
    for label,field in metrics.items():
        st.subheader(label,anchor=False)
        fig=cov.ui.comparison_chart(points,{field:label},list(names.values()),budgets,
                                    reference=names.get(ref),fit_budget_axis=True,solid_lines=True,styles=STYLES)
        fig.layout.annotations=()
        fig.update_layout(height=520,hovermode="x unified",margin=dict(t=18,b=144),
                          legend=dict(y=-.19,entrywidthmode='fraction',entrywidth=.32))
        fig.update_xaxes(title_text='Label budget')
        fig.update_yaxes(title_text='Gain over reference (pp)' if ref else 'Test accuracy')
        for trace in fig.data:
            trace.hovertemplate=trace.legendgroup+" · "+("%{y:+.2f} pp" if ref else "%{y:.2f}%")+"<extra></extra>"
        st.plotly_chart(fig,width='stretch',key=prefix+'_'+field,config={'displaylogo':False})


def human_results(bank):
    cpu=pd.read_csv(ROOT/'human_cpu.csv')
    cpu=cpu[cpu.bank.eq(bank)]
    ref=cov.encoder_results(bank)
    part=ref[ref.method.isin(cov.REFERENCES)]
    rel=cov.released_scores(bank).assign(method='released_uherding')
    new=pd.read_csv(ROOT/'accuracy.csv')
    measured=pd.concat([part,rel,new[new.bank.eq(bank) & new.method.isin(CANDIDATES)]],ignore_index=True)
    measured=measured[measured.condition.eq('cifar100n')&measured.budget.isin(HORIZON)]
    matching=['method','condition','budget','seed','membership_key','annotation_sha256']
    joined=cpu.merge(measured[matching+['one_nn']],on=matching,validate='one_to_one')
    if (len(joined)!=len(HUMAN)*len(HORIZON) or joined.annotation_sha256.nunique()!=1 or
        joined.duplicated(['method','budget']).any() or set(joined.method)!=set(HUMAN) or
        not joined[['one_nn','cpu_mlp']].apply(lambda s:s.between(0,100)).all().all()):
        raise ValueError('Incomplete or unpaired human-label scores')
    return joined


def human_table(data):
    out=[]
    for metric,title in [('cpu_mlp','CPU MLP'),('one_nn','Cosine 1NN')]:
        w=data.pivot(index='budget',columns='method',values=metric)
        refs=w.drop(columns=list(CANDIDATES)).rename(columns=HUMAN)
        refs['Best excluding NPC']=refs.drop(columns=[HUMAN['npc']]).max(axis=1,skipna=False)
        refs['Best including NPC']=refs.max(axis=1,skipna=False)
        for method in CANDIDATES:
            for k,d in refs.rsub(w[method],axis=0).round(6).items():
                out.append(dict(Evaluation=title,Method=HUMAN[method],Reference=k,Wins=int(d.gt(0).sum()),
                                Ties=int(d.eq(0).sum()),Losses=int(d.lt(0).sum()),
                                **{'Mean gain (pp)':round(d.mean(),3)}))
    return pd.DataFrame(out)


def human(view):
    bank=BANKS[st.selectbox('CIFAR-100N feature bank',[k for k,b in BANKS.items() if b!='imagenet50'],key='ch_hbank')]
    st.caption("Fixed human labels and clean CIFAR-100 test images. Every MLP was retrained on CPU for 300 epochs. "
               "Netta’s NPC uses its original AUM-retained set. The other methods keep all labels. "
               "The closer-only rule uses a new image only if it can become the nearest representative.")
    ref=st.selectbox('Reference',list(HUMAN),format_func=HUMAN.get,key='ch_href') if view=='Accuracy vs. reference' else None
    data=human_results(bank)
    curves,summary=st.tabs(['Learning curves','Scorecard'])
    with curves:
        draw(data,HUMAN,{'MLP · CPU':'cpu_mlp','Cosine 1NN':'one_nn'},ref,'ch_h')
    with summary:
        st.caption('Each experimental rule versus the same five references, 100–1,400 labels. '
                   'The two best-reference rows take the highest accuracy at every budget.')
        st.dataframe(human_table(data),hide_index=True,width='stretch')


def byol_radius():
    with st.expander('BYOL · ProbCover radius 0.60 or 0.65'):
        st.caption('The historical clean test sweep favored 0.60 for 1NN and 0.65 for the MLP. '
                   'Each row uses the same diminishing disagreement rule at one fixed radius. '
                   'Both radii appear as plain ProbCover references. Each entry gives wins / 14 (mean pp). '
                   'The first panel adds both U-Herding implementations and MaxHerding to the strongest control. '
                   'The three new draws only add MaxHerding. These comparisons exclude NPC.')
        rows=pd.read_csv(ROOT/'radius_compare.csv')
        rows['score']=rows.apply(lambda r:f"{r.wins}/14 ({r.mean_pp:+.2f})",axis=1)
        for trial,title in [('discount','Two additional symmetric draws'),('unseen','Three new draws')]:
            st.markdown('**'+title+'**')
            frame=rows[rows.study.eq(trial)].pivot(index=['condition','method'],columns='reference',values='score')
            frame.index=frame.index.set_names(['Noise','Candidate radius'])
            frame=frame.rename(index=cov.ui.condition_name,level=0).rename(index={'discount060':'0.60','pc_every_decay':'0.65'},level=1)
            st.dataframe(frame.rename(columns={'control060':'ProbCover 0.60','probcover':'ProbCover 0.65',
                                               'strongest':'Strongest control'}).reset_index(),width='stretch',hide_index=True)


def reach(bank):
    with st.expander("Did a closer image receive the votes?"):
        st.caption('Symmetric 20% and 40%, 200–1,400 labels. The first column measures the percentage of vote mass '
                   'spent on targets whose previous nearest representative remained closer than every new center. '
                   'The error columns use hidden training labels only after selection to count wrong annotations '
                   'and the share of the training pool whose nearest representative has a wrong annotation.')
        data=pd.read_csv(ROOT/f'vote_check_{bank}.csv')
        data=data[data.condition.str.startswith('sym') & data.budget.gt(100)]
        table=data.groupby('method')[['vote_miss_pct','corrupted_pct','corrupt_owner_pct','covered_pct']].mean()
        labels={'unit':'ProbCover','pc_every_decay':'Diminishing votes','pc_every_vote':'All-target disagreement',
                'pc_reopen_direct':'Direct reopening','pc_closer_every_decay':HUMAN[CANDIDATE],
                'pc_closer_every_vote':'Closer only · disagreement','pc_closer_reopen_direct':'Closer only · direct'}
        st.dataframe(table.rename(index=labels,columns={'vote_miss_pct':'Missed votes (%)','covered_pct':'Coverage (%)',
                       'corrupted_pct':'Wrong labels (%)','corrupt_owner_pct':'Pool with wrong representative (%)'}).round(2),
                     width='stretch')


def validate_pairs(frame,previous=None):
    key=['bank','condition','radius','budget','method']
    required=key+['annotation_sha256','npc_linear','one_nn','seed','kept','selected_hash','mask_hash']
    q=frame[required].copy()
    if q.duplicated(key).any() or q.isna().any().any():
        raise ValueError('Duplicate or missing NPC pair')
    if not (q.bank.isin(BANKS.values()) & q.method.isin(NPC) & q.budget.isin(HORIZON) & q.seed.eq(0)
            & q.kept.between(1,q.budget) & q.npc_linear.between(0,100) & q.one_nn.between(0,100)
            & (q.radius.eq(.65) | (q.radius.eq(.85)&q.bank.eq('imagenet50')))
            & q.selected_hash.str.fullmatch('[a-f0-9]{64}') & q.mask_hash.str.fullmatch('[a-f0-9]{64}')).all():
        raise ValueError('Unexpected NPC protocol or metric')
    controls=pd.read_csv(ROOT/'archive_native.csv')[['bank','condition','annotation_sha256']].drop_duplicates()
    if len(q.merge(controls,on=list(controls),validate='many_to_one'))!=len(q):
        raise ValueError('Unexpected annotation vector')
    if not q.groupby(key[:3]).size().eq(28).all():
        raise ValueError('Incomplete NPC trajectory')
    first=q[q.budget.eq(100)].groupby(key[:3])
    if not (first.selected_hash.nunique().eq(1)&first.mask_hash.nunique().eq(1)).all():
        raise ValueError('Mismatched initial selection or mask')
    if previous is not None:
        same=q.merge(previous,on=key,validate='one_to_one')
        if len(same)!=len(previous):
            raise ValueError('A completed NPC trajectory disappeared')
        for k in set(required)-set(key):
            if not (same[k+'_x']==same[k+'_y']).all():
                raise ValueError('A completed NPC trajectory changed')
    return q.sort_values(key)


@st.cache_data(ttl=180,show_spinner=False)
def sync_pairs():
    sock=Path(f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock')
    if not sock.is_socket():return None
    try:
        proc=subprocess.run(['ssh','-S',str(sock),'-o','BatchMode=yes','-o','ProxyCommand=false',
                             'tomn@phoenix-gw.cs.huji.ac.il','python3',
                             '/cs/labs/daphna/tomn/projects/cov_reject_20261215/export_pairs.py'],
                            timeout=20,check=True,capture_output=True)
        rows=json.loads(proc.stdout)
        if not rows:
            return 0 if not NPC_SCORES.exists() else None
        old=pd.read_csv(NPC_SCORES) if NPC_SCORES.is_file() else None
        data=validate_pairs(pd.DataFrame(rows),old)
        if old is None or len(data)>len(old):
            with NamedTemporaryFile('w',dir=ROOT,delete=False) as f:
                data.to_csv(f,index=False)
            Path(f.name).replace(NPC_SCORES)
        return len(data)
    except (OSError,KeyError,TypeError,ValueError,subprocess.SubprocessError):
        return None


@st.fragment(run_every=240)
def watch():
    stamp=NPC_SCORES.stat().st_mtime_ns if NPC_SCORES.is_file() else 0
    if sync_pairs() is None:
        st.caption('The live NPC check is unavailable. Only verified pairs are shown.')
    elif NPC_SCORES.is_file() and NPC_SCORES.stat().st_mtime_ns!=stamp:
        st.rerun()


def npc(view):
    bank=BANKS[st.selectbox('Dataset and feature bank',list(BANKS),key='cova_npcbank')]
    candidates=['clean',*cov.SYNTHETIC]+([] if bank=='imagenet50' else ['cifar100n'])
    case=st.selectbox('Noise condition',candidates,format_func=cov.ui.condition_name,key='cova_npc_case')
    radius=st.radio('Radius',[.65,.85],horizontal=True,key='cova_npcr') if bank=='imagenet50' else .65
    st.caption('Netta’s NPC with the original 500-epoch linear classifier and AUM. After 100 labels, '
               'one uncovered target gives 1/(1+r) votes when r rejected centers cover it. '
               'The baseline always gives it one. Both runs use the same radius and noise vector.')
    if radius==.85:
        st.caption('The matched 0.85 comparison uses a radius selected on clean ProbCover test accuracy. '
                   'The original NPC radius is 0.65.')
    if cov.sync.ENABLED.is_file():watch()
    scores=validate_pairs(pd.read_csv(NPC_SCORES)) if NPC_SCORES.exists() else pd.DataFrame()
    st.caption(f"{len(scores)//28} / 38 paired trajectories verified across all settings.")
    subset=scores if scores.empty else scores[scores.bank.eq(bank)&scores.radius.eq(radius)]
    rows=subset if subset.empty else subset[subset.condition.eq(case)]
    ref='unit' if view=='Accuracy vs. reference' else None
    plots,summary=st.tabs(['Learning curves','Scorecard'])
    with plots:
        if rows.empty:
            st.info("Awaiting both matched trajectories for this setting.")
        else:
            draw(rows,NPC,{'NPC · original linear':'npc_linear','Cosine 1NN':'one_nn'},ref,'ch_npc')
            st.dataframe(rows.pivot(index='budget',columns='method',values='kept').rename(columns=NPC),width='stretch')
    with summary:
        if subset.empty:
            st.info("No completed pairs for this bank and radius.")
        else:
            for label,field in [('Original NPC linear','npc_linear'),('Cosine 1NN','one_nn')]:
                st.subheader(label,anchor=False)
                st.dataframe(cov.scorecard(subset,list(NPC),'unit',field,NPC),hide_index=True,width='stretch')
    st.subheader("Why discount rejected centers?",anchor=False)
    st.caption("Separate historical check on the original 0.65 graph, 200–1,400 labels. Each new image is "
               "grouped by how many centers rejected in the previous round covered it. The last column shows "
               "how many new labels AUM kept. Differences can reflect the mix of budgets and noise settings. "
               "This table uses outer AUM masks and does not measure gains from the new method.")
    history=pd.read_csv(ROOT/'npc_return.csv')
    hist=history[history.bank.eq(bank)&history.budget.gt(100)]
    chosen=st.radio("Historical condition",["Symmetric 20–50%","Selected noise condition"],
                    horizontal=True,key="cova_return_case")
    hist=hist[hist.condition.eq(case) if chosen.startswith('Selected') else hist.condition.str.startswith('sym')]
    report=hist.groupby('rejected_balls')[['selected','retained']].sum().reset_index()
    report['Retained (%)']=(100*report.retained/report.selected).round(1)
    report['rejected_balls']=report.rejected_balls.replace({0:'0',1:'1',2:'2 or more'})
    st.dataframe(report.rename(columns={'rejected_balls':'Prior rejected centers','selected':'Selected','retained':'Retained'}),
                 hide_index=True,width='stretch')


def closer_summary(data):
    """Wins after averaging the paired gains over five new noise draws."""
    summaries=[]
    d=data[data.reference.eq("best2") & data.cap.eq(1400)]
    for label, key in BANKS.items():
        row={"Dataset and feature bank":label}
        subset=d[d.bank.eq(key)]
        if sorted(subset.condition) != sorted(cov.SYNTHETIC):
            raise ValueError("Incomplete five-draw comparison")
        for prefix, regime in [('sym','Symmetric'),('asym','Asymmetric')]:
            rates=subset[subset.condition.str.startswith(prefix)]
            row[regime]=f"{rates.wins.sum()}/56 ({round(rates.mean_pp.mean(),6):+.2f})"
        summaries.append(row)
    return pd.DataFrame(summaries)


def locked(bank,case):
    st.subheader('Closer only · disagreement on five new noise draws',anchor=False)
    st.caption('Cosine 1NN. The acquisition rule was fixed before these draws. Each win uses the mean gain over '
               'the five draws at one budget and rate. The reference is the higher of ProbCover and MaxHerding '
               'for each draw. Entries show wins / budgets (mean pp). The same test images are used throughout.')
    data=pd.read_csv(ROOT/'locked.csv')
    st.dataframe(closer_summary(data),width='stretch',hide_index=True)
    if case in cov.SYNTHETIC:
        paired_plot(bank,case)
    names={'best2':'Best of two','maxherding':'MaxHerding','probcover':'ProbCover','with060':'Also including radius 0.60'}
    part=data[data.bank.eq(bank)&data.reference.isin(names)].copy()
    part['entry']=part.apply(lambda r:f"{r.wins}/{int(r.cap/100)} ({r.mean_pp:+.2f})",axis=1)
    table=part.pivot(index='condition', columns=['cap','reference'],values='entry').reindex(cov.SYNTHETIC)
    table=table.rename(columns={1400:'100–1,400',2000:'100–2,000',**names},index=cov.ui.condition_name)
    st.dataframe(table,width='stretch')
    st.caption('No NPC or U-Herding results enter these two tables. The BYOL radius sensitivity check also '
               'compares against ProbCover at 0.60. The ImageNet50 radius 0.85 was selected on the clean test set.')
    with st.expander("Majority gap · 40% and 50% asymmetric noise"):
        st.caption("Exploratory check on the same five draws. Change the target vote from the number of "
                   "disagreements to the gap between the leading class count and the current label count. "
                   "Positive values favor majority gap. Best of two includes MaxHerding and ProbCover.")
        m=pd.read_csv(ROOT/'majority.csv')
        m=m[m.bank.eq(bank) & m.reference.isin(['best2','pc_closer_every_vote'])].copy()
        m['entry']=m.apply(lambda r:f"{r.wins}/{int(r.cap/100)} ({r.mean_pp:+.2f})",axis=1)
        check=m.pivot(index='condition',columns=['cap','reference'],values='entry')
        check=check.rename(index=cov.ui.condition_name,columns={1400:'100–1,400',2000:'100–2,000',
                            'pc_closer_every_vote':'Closer only · disagreement','best2':'Best of two'})
        st.dataframe(check,width='stretch')
    with st.expander("Predicted change · raw on the same five asymmetric draws"):
        st.caption("Positive gains favor the raw signed rule. Each cell shows wins / budgets (mean pp). "
                   "Best of two compares with the higher of ProbCover and MaxHerding in each draw.")
        m=pd.read_csv(ROOT/'switch_repeats.csv')
        m=m[m.bank.eq(bank) & m.reference.isin(['best2','pc_closer_every_vote'])].copy()
        m['entry']=m.apply(lambda r:f"{r.wins}/{int(r.cap/100)} ({r.mean_pp:+.2f})",axis=1)
        check=m.pivot(index='condition',columns=['cap','reference'],values='entry')
        check=check.rename(index=cov.ui.condition_name,columns={1400:'100–1,400',2000:'100–2,000',
                            'pc_closer_every_vote':'Closer only · disagreement','best2':'Best of two'})
        st.dataframe(check,width='stretch')
    if cov.sync.ENABLED.is_file():
        watch_controls()
    scores=ROOT/'locked_u.csv'
    if scores.exists():
        u=pd.read_csv(scores)
        u=u[u.bank.eq(bank)].copy()
        if not u.empty:
            st.markdown('**Including both U-Herding implementations · 100–1,400**')
            st.caption('Only completed five-draw symmetric rates appear. The fixed human labels appear separately '
                       'as one measurement per budget. Best of four includes both U-Herding versions.')
            u['gain']=u.apply(lambda r:f"{r.wins}/14 ({r.mean_pp:+.2f})",axis=1)
            result=u.pivot(index='condition',columns='reference',values='gain')
            mapping={k:HUMAN[k] for k in ('probcover','maxherding','uherding','released_uherding')}
            mapping['with_published']='Best of four'
            st.dataframe(result.rename(columns=mapping,index=cov.ui.condition_name),width='stretch')


def paired_gains(scores,bank,case):
    methods=['pc_closer_every_vote','probcover','maxherding']
    part=scores[scores.bank.eq(bank)&scores.condition.eq(case)&scores.method.isin(methods)]
    keys=['draw','budget']
    if (part.duplicated(keys+['method']).any() or not part.groupby(keys).annotation_sha256.nunique().eq(1).all()
        or part.annotation_sha256.nunique()!=5 or not part.groupby('draw').annotation_sha256.nunique().eq(1).all()
        or not part.one_nn.between(0,100).all() or not part.seed.eq(0).all()):
        raise ValueError("Mismatched annotations or acquisitions in the locked study")
    score=part.pivot(index=keys,columns='method',values='one_nn').reindex(columns=methods)
    if (len(score)!=100 or score.isna().any().any() or set(part.budget)!=set(cov.BUDGETS)
        or set(part.draw.astype(int))!=set(range(2026121511,2026121516))):
        raise ValueError("Expected 20 measured budgets for all five draws")
    current=score.pop(methods[0])
    return (current-score.max(axis=1)).unstack('draw').round(6)


def paired_plot(bank,case):
    import plotly.graph_objects as go
    gains=paired_gains(pd.read_csv(ROOT/'locked_scores.csv',dtype={'draw':str}),bank,case)
    lo,hi=gains.min(1),gains.max(1)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=gains.index,y=hi,mode='lines',line_width=0,showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=gains.index,y=lo,mode='lines',line_width=0,fill='tonexty',
                             fillcolor='rgba(0,145,125,.16)',showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=gains.index,y=gains.mean(axis=1),mode='lines+markers',name='Closer only · disagreement',
                             customdata=list(zip(lo,hi)),line_color='#01927e',showlegend=False,
                             hovertemplate='Closer only · disagreement<br>Mean %{y:+.2f} pp<br>Range %{customdata[0]:+.2f} to %{customdata[1]:+.2f} pp<extra></extra>'))
    fig.add_hline(y=0,line_width=1,line_color='#858990')
    fig.update_layout(hovermode='x unified',height=335,margin=dict(t=5,b=20),
                      xaxis=dict(title='Label budget',tickmode='array',tickvals=[100,*range(200,2001,200)]),
                      yaxis_title='Gain over better reference (pp)')
    st.markdown(f'**Closer only · disagreement · {cov.ui.condition_name(case)}**')
    st.caption('Line = mean gain over the stronger of MaxHerding and ProbCover. Shading spans the lowest to '
               'highest gain from the five draws. The range describes observed variation across draws.')
    st.plotly_chart(fig,width='stretch',key='ch_locked_draws',config={'displaylogo':False})


def accept_controls(scores,root=ROOT):
    """Keep the last verified scores if a remote job is incomplete or changed."""
    from matched_research.omega_search.cov_weight_20261215.controls import collect
    old_path=root/'locked_u_scores.csv'
    board=root/'locked_u.csv'
    frame=collect.read_scores(scores)
    if frame.empty:
        if old_path.exists():
            raise ValueError('Earlier U controls missing')
        return 0
    if old_path.exists():
        old=pd.read_csv(old_path,dtype={'draw':str})
        key=collect.KEY+['method','seed','annotation_sha256','membership_key']
        check=old.merge(frame,on=key,validate='one_to_one')
        if len(check)!=len(old) or (check.one_nn_x-check.one_nn_y).abs().gt(1e-6).any():
            raise ValueError('Completed U controls changed')
        if len(old)==len(frame) and board.exists():
            return len(frame)//14
    data=pd.read_csv(root/'locked_scores.csv',dtype={'draw':str})
    paired=collect.join(data,frame)
    for df,path in [(frame,old_path),(paired,board)]:
        if df.empty:
            continue
        with NamedTemporaryFile('w',dir=root,delete=False) as f:
            df.to_csv(f,index=False,float_format='%.6f')
        Path(f.name).replace(path)
    return len(frame)//14


@st.cache_data(ttl=240,show_spinner=False)
def refresh_controls():
    from tempfile import TemporaryDirectory
    sock=Path(f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock')
    if not sock.is_socket():
        return None
    try:
        with TemporaryDirectory() as folder:
            work=Path(folder)
            (work/'tasks.json').write_bytes((ROOT/'controls/tasks.json').read_bytes())
            (work/'scores').mkdir()
            subprocess.run(['rsync','-rt','--include=*.csv','--exclude=*',
                            '-e',f'ssh -S {sock} -o BatchMode=yes -o ProxyCommand=false',
                            'tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/cov_closer_u_20261215/scores/',
                            str(work/'scores')+'/'],timeout=20,check=True,capture_output=True)
            return accept_controls(work)
    except (OSError,AssertionError,KeyError,ValueError,TypeError,subprocess.SubprocessError):
        return None


@st.fragment(run_every=300)
def watch_controls():
    path=ROOT/'locked_u.csv'
    if path.is_file() and (ROOT/'locked_u_scores.csv').is_file():
        if len(pd.read_csv(ROOT/'locked_u_scores.csv'))==124*14 and len(pd.read_csv(path))==70:
            st.caption('All 124 U-Herding control acquisitions verified across the five synthetic draws and fixed human labels.')
            return
    before=path.stat().st_mtime_ns if path.is_file() else 0
    total=refresh_controls()
    if total is None:
        st.caption('Live U-Herding check unavailable. Previously verified scores stay visible.')
    elif path.is_file() and path.stat().st_mtime_ns!=before:
        st.rerun()
    else:
        st.caption(f'Fresh U-Herding controls · {total} of 124 acquisitions verified. A rate enters the '
                   'separate table when both controls complete all five draws. Human labels are fixed.')


def mechanism_table(data,bank,case):
    rows=data[data.bank.eq(bank)&data.condition.eq(case)&data.budget.isin(HORIZON)]
    names={'probcover':'ProbCover','maxherding':'MaxHerding',
           'pc_closer_every_vote':'Closer only · disagreement'}
    fields={'labeled_noise':'Wrong labels (%)','exposure':'Predictions using a wrong label (%)',
            'semantic':'Source class matches (%)','harm':'Lost (pp)','rescue':'Gained (pp)',
            'accuracy':'Accuracy (%)'}
    expected=1 if case=='cifar100n' else 5
    if (len(rows)!=3*len(HORIZON) or rows.duplicated(['method','budget']).any()
        or set(rows.method)!=set(names) or not rows.draws.eq(expected).all()
        or not rows[list(fields)].apply(lambda s:s.between(0,100)).all().all()
        or (rows.semantic-rows.harm+rows.rescue-rows.accuracy).abs().max()>1e-5):
        raise ValueError('Incomplete accuracy breakdown')
    mean=rows.groupby('method')[list(fields)].mean().reindex(names)
    return mean.rename(columns=fields,index=names).rename_axis('Method').reset_index()


def show_mechanism(bank,case):
    if case=='clean':
        return
    m=mechanism_table(pd.read_csv(ROOT/'mechanism.csv'),bank,case)
    with st.expander('Why did the 1NN score change?'):
        st.caption('Each test prediction uses the observed label of one nearest training image. A wrong label '
                   'can affect many predictions or none. Wrong labels counts the fraction of labeled images with '
                   'incorrect annotations. The next column counts the fraction of predictions that use them.')
        st.dataframe(m.round(2),hide_index=True,width='stretch')
        st.markdown('**Accuracy = source class matches − lost + gained.** A source match means the closest '
                    'labeled image and test image truly belong to the same class. Lost counts matches spoiled '
                    'by incorrect labels. Gained counts mismatches accidentally corrected by noise.')
        draws='one fixed human annotation vector' if case=='cifar100n' else 'five paired noise draws'
        st.caption(f'After-selection analysis using {draws}, averaged across 100–1,400 labels. '
                   'True training labels were used only for this diagnostic after every selection and prediction was saved.')


def reach_panel(bank):
    with st.expander("Should previously unreached targets keep their full vote?"):
        st.caption("Wins / budgets (mean pp) for coverage first on the same five exploratory draws. "
                   "The first reference is the stronger of MaxHerding and ProbCover. The second is the "
                   "earlier closer-only disagreement rule. Both methods keep all labeled images.")
        data=pd.read_csv(ROOT/'reach_five.csv')
        m=data[data.bank.eq(bank) & data.reference.isin(['best2','pc_closer_every_vote'])].copy()
        m['entry']=m.apply(lambda r:f"{r.wins}/{int(r.cap/100)} ({r.mean_pp:+.2f})",axis=1)
        check=m.pivot(index='condition',columns=['cap','reference'],values='entry').reindex(cov.SYNTHETIC)
        st.dataframe(check.rename(index=cov.ui.condition_name,columns={1400:'100–1,400',2000:'100–2,000',
                     'pc_closer_every_vote':'Closer only · disagreement','best2':'Best of two'}),width='stretch')


SHARED={'spread':'Shared votes','direct':'Shared + direct','sqrt':'Shared · square root',
        'equal':'Shared · normalized','cap':'Shared · capped','stop':'Shared · uncovered only',
        'remaining':'Shared · fraction left','binary':'ProbCover · fraction left',
        'walk':'First-hit disagreement','rival':'First-hit rival',
        'pc_attainable':'ProbCover · best local coverage','pc_possible':'ProbCover · full local coverage',
        'mh_attainable':'MaxHerding · best local coverage','mh_possible':'MaxHerding · full local coverage'}
STYLES.update({m:(color,'solid',shape) for m,color,shape in zip(SHARED.values(),
    ['#00865F','#C3372E','#7C3FBD','#009CC6','#A26315','#5B7800','#492DA4','#834125','#BB1976','#34A447','#003CB1','#9451A2','#2D8D96','#533700'],
    ['triangle-up','diamond','circle','square','triangle-up','circle','diamond','square','x','star','star','cross','triangle-down','x'],strict=True)})
STYLES['ProbCover · 0.65']=('#976716','solid','triangle-down')


MORE={
    'pc_compete_share':('ProbCover · expected share','#603091','star'),
    'pc_compete_miss':('ProbCover · random miss','#1F7294','triangle-up'),
    'pc_compete_hit':('ProbCover · random hit','#833441','circle'),
    'mh_compete_share':('MaxHerding · expected share','#256C93','star'),
    'mh_compete_miss':('MaxHerding · random miss','#8E8010','cross'),
    'mh_compete_hit':('MaxHerding · random hit','#BA4B18','circle'),
    'pc_reach_count':('ProbCover · discount each path','#BA6A18','square'),
    'pc_reach_once':('ProbCover · discount once','#8A50C6','diamond'),
    'mh_reach_count':('MaxHerding · discount each path','#007990','circle'),
    'mh_reach_once':('MaxHerding · discount once','#AD335C','x'),
    'cold_source':('Shared votes · graph agreement','#007C5C','triangle-up'),
    'cold_spread':('Shared votes · no graph','#0070DA','circle'),
    'cold_equal':('Normalized · from zero','#AF4530','square'),
    'source':('Graph agreement · after 100','#946421','triangle-down'),
    'target':('Graph agreement · target','#BB3460','diamond'),
    'coherent':('Graph agreement · neighbors','#811973','cross'),
    'nearest_spread':('Shared votes · nearest owner','#9663B9','square'),
    'nearest_source':('Graph agreement · nearest owner','#1999AC','diamond'),
    'nearest_target':('Target agreement · nearest owner','#A74486','x'),
    'nearest_equal':('Normalized · nearest owner','#497637','circle'),
    'nearest_direct':('Shared + direct · nearest owner','#257392','star'),
    'graph_agreement':('Graph proxy · nearest owner','#5C8E1A','triangle-up'),
    'graph_coverage':('Graph proxy + coverage','#C84D19','star'),
    'graph_no_self':('Graph proxy · exclude self','#093AB3','cross'),
    'graph_inside':('Graph proxy · in ball','#386F34','diamond'),
    'pc_incoming_ball':('ProbCover · incoming ball votes','#168195','square'),
    'pc_incoming_local':('ProbCover · incoming 13-NN votes','#3912AA','cross'),
    'mh_incoming_ball':('MaxHerding · incoming ball votes','#DC3148','x'),
    'mh_incoming_local':('MaxHerding · incoming 13-NN votes','#5D5AC2','triangle-down'),
    'shared_incoming_ball':('Shared · incoming ball votes','#56983B','square'),
    'shared_incoming_local':('Shared · incoming 13-NN votes','#B86708','triangle-up')
}
SHARED.update({m:style[0] for m,style in MORE.items()})
STYLES.update({name:(color,'solid',symbol) for name,color,symbol in MORE.values()})


def spread_parent(method):
    if method.startswith('mh_'):return 'maxherding'
    if method.startswith('shared_incoming'):return 'cold_spread'
    return 'plain'


def spread_results():
    scores=pd.read_csv(ROOT/'spread.csv')
    if len(scores)!=580 or scores.duplicated(['bank','condition','budget']).any():
        raise ValueError('Missing or repeated spread scores')
    for bank,radius in [('byol',.6),('simclr',.65),('imagenet50',.85)]:
        subset=scores[scores.bank.eq(bank)]
        expected=['clean',*cov.SYNTHETIC]+([] if bank=='imagenet50' else ['cifar100n'])
        if not subset.radius.eq(radius).all() or set(subset.condition)!=set(expected):
            raise ValueError('Unexpected radius or annotations')
        for c,part in subset.groupby('condition'):
            if sorted(part.budget)!=cov.BUDGETS:
                raise ValueError('Missing budget')
            ids=[m for m in SHARED if not c.startswith(('sym','asym')) or m not in ('walk','rival')]
            if part[ids].isna().any().any():
                raise ValueError('Incomplete candidate history')
            first=part[part.budget.eq(100)].iloc[0]
            for m in ids:
                if m.startswith(('cold_', 'pc_incoming_', 'shared_incoming_')):
                    continue
                parent=spread_parent(m)
                if abs(first[m]-first[parent])>1e-5:
                    raise ValueError('First batch differs from its parent')
            small=part[part.budget.isin(HORIZON)]
            refs=['plain','probcover','maxherding','uherding','published']
            for name,columns in [('strongest',refs),('all',refs+['npc'])]:
                if not small[name].eq(small[columns].max(axis=1,skipna=False)).all():
                    raise ValueError('Incomplete comparison')
    return scores


def spread_table(data):
    out=[]
    for m,title in SHARED.items():
        if data[m].isna().all():
            continue
        parent=spread_parent(m)
        row={'Method':title,'Parent':{'maxherding':'MaxHerding','plain':'ProbCover','cold_spread':SHARED['cold_spread']}[parent]}
        for ref,label in [(parent,'Paired parent'),('strongest','Best without NPC'),('all','Best including NPC')]:
            delta=(data[m]-data[ref]).round(6)
            if len(delta)!=14 or delta.isna().any():
                raise ValueError('Expected exactly 14 paired budgets')
            row[label]=f'{delta.gt(0).sum()}/14 ({delta.mean():+.2f})'
        out.append(row)
    return pd.DataFrame(out)


def spread(view):
    a,b=st.columns([1.25,1])
    bank=BANKS[a.selectbox('Dataset and feature bank',list(BANKS),key='cova_sp_bank')]
    cases=['clean',*cov.SYNTHETIC]+([] if bank=='imagenet50' else ['cifar100n'])
    case=b.selectbox('Noise condition',cases,format_func=cov.ui.condition_name,key='cova_sp_case')
    data=spread_results()
    part=data[data.bank.eq(bank)&data.condition.eq(case)]
    st.caption(f'The ball radius is {part.radius.iloc[0]:.2f}. '
               'Radii were chosen on the clean test set. Treat these comparisons as exploratory. '
               'Graph agreement and its no-graph control start at zero, as do normalized from zero '
               'and incoming votes on ball or shared scores. Others use their parent’s first 100. NPC keeps its AUM filter.')
    st.markdown('**Shared votes** splits each covered image’s vote equally among the neighborhoods that contain it. '
                'A candidate earns only the increase over the best vote each target has already received.')
    refs={'plain':'ProbCover','maxherding':'MaxHerding','uherding':HUMAN['uherding'],
          'published':HUMAN['released_uherding'],'npc':'Netta’s NPC'}
    if bank=='byol':
        refs['probcover']='ProbCover · 0.65'
    chosen=st.multiselect('Acquisition variants',list(SHARED),default=['spread'],format_func=SHARED.get,key='cova_sp_vars')
    active={m:SHARED[m] for m in chosen if part[m].notna().all()}
    if len(active)!=len(chosen):
        st.caption('First-hit weights were tested on clean and human labels only.')
    names={**refs,**active}
    ref=st.selectbox('1NN reference',list(refs),format_func=refs.get,key='cova_sp_ref') if view=='Accuracy vs. reference' else None
    curves,summary=st.tabs(['Learning curves','Scorecard'])
    cpu=None
    if case in ('clean','cifar100n'):
        cpu=pd.concat([pd.read_csv(ROOT/f'{tag}_cpu.csv') for tag in ['spread','nearest','coherence']])
        cpu=cpu[cpu.bank.eq(bank)&cpu.condition.eq(case)]
        paired=cpu.pivot(index='budget',columns='method',values='cpu_mlp')
        if list(paired.index)!=HORIZON or paired.isna().any().any() or paired.loc[100,['plain','spread','nearest_spread']].nunique()!=1:
            raise ValueError('Incomplete matched MLP scores')
    with curves:
        fits={'plain':'ProbCover',**{m:active[m] for m in active if m in ('spread','nearest_spread','cold_source')}}
        if cpu is not None and len(fits)>1:
            st.caption('The CPU MLP check covers measured variants vs. matched ProbCover, 100–1,400 labels.')
            draw(cpu[cpu.method.isin(fits)],fits,{'MLP · paired CPU check':'cpu_mlp'},
                 'plain' if ref else None,'ch_spcpu')
        long=part.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        draw(long,names,{'Cosine 1NN':'one_nn'},ref,'ch_spnn',cov.BUDGETS)
        if part[list(names)].isna().any().any():
            st.caption('Some reference runs stop at 1,400 or 1,500. Gaps have no measured score.')
    with summary:
        st.caption('Cosine 1NN · wins over 14 budgets, mean gain in percentage points in parentheses. '
                   'The strongest reference is chosen separately at each budget from MaxHerding, both U-Herding runs '
                   'and ProbCover including both BYOL radii. The last column adds NPC with its original AUM mask. Ties do not count as wins.')
        st.dataframe(spread_table(part[part.budget.isin(HORIZON)]),width='stretch',hide_index=True)
        st.subheader('Shared votes across feature banks',anchor=False)
        table=[]
        for label,other in BANKS.items():
            q=data[data.condition.eq(case)&data.bank.eq(other)&data.budget.isin(HORIZON)]
            if len(q):
                row=spread_table(q).iloc[0].to_dict()
                table.append({'Dataset and features':label,**{k:v for k,v in row.items() if k not in ('Method','Parent')}})
        st.dataframe(pd.DataFrame(table),width='stretch',hide_index=True)
        if cpu is not None:
            stats=pd.read_csv(ROOT/'spread_uncertainty.csv')
            stat=stats[stats.bank.eq(bank)&stats.condition.eq(case)].iloc[0]
            d=part[part.budget.isin(HORIZON)]
            if abs((d.spread-d.plain).mean()-stat.gain)>1e-5:
                raise ValueError('Mismatched paired interval')
            st.caption(f'Shared votes vs. paired ProbCover on this bank · 1NN {stat.gain:+.2f} pp, '
                       f'95% interval [{stat.lower:+.2f}, {stat.upper:+.2f}]. '
                       '5,000 resamples of test images within class, keeping all 14 budgets together. '
                       'The interval conditions on these selections and excludes variation from tuning or new training pools.')
            delta=(paired.spread-paired.plain).round(6)
            st.subheader('Shared votes vs. ProbCover · MLP',anchor=False)
            st.caption(f'{delta.gt(0).sum()}/14 wins and {delta.eq(0).sum()} ties. Mean gain {delta.mean():+.2f} pp.')
            st.dataframe(paired[['plain','spread']].rename(columns={'spread':'Shared votes','plain':'ProbCover'}).assign(
                **{'Gain (pp)':delta}).rename_axis('Labels').reset_index(),width='stretch',hide_index=True)

        with st.expander('Why does sharing votes change the selected images?'):
            st.markdown('**Shared score = ordinary coverage − split cost.** Each target gets more credit when '
                        'one selected ball can cover its nearby images together. The split cost is the credit '
                        'lost when those images are covered by different balls.')
            g=pd.read_csv(ROOT/'spread_geometry.csv')
            g=g[g.bank.eq(bank)&g.budget.isin(HORIZON)].set_index(['method','budget'])[['covered','shared','split_cost']]
            change=g.loc['spread']-g.loc['plain']
            if len(change)!=14 or (change.covered-change.split_cost-change.shared).abs().max()>1e-5:
                raise ValueError('Inconsistent geometry')
            st.caption('Mean changes vs. paired ProbCover over 100–1,400 labels. Values are percentages of the '
                       'training pool. Selection uses the same features for every noise setting.')
            st.dataframe(pd.DataFrame([{'Coverage (pp)':change.covered.mean(),'Split cost (pp)':change.split_cost.mean(),
                                        'Shared score (pp)':change.shared.mean()}]).round(3),hide_index=True,width='stretch')


def recheck_table(bank,case):
    methods={'locked':'Closer only · disagreement','region_fallback_retest':'Region fallback',
             'two_retest':'Two plausible labels','two_half_retest':'Half credit for runner-up'}
    rows=[]
    for fname,title in methods.items():
        data=pd.read_csv(ROOT/f'{fname}.csv')
        x=data[data.bank.eq(bank)&data.condition.eq(case)&data.cap.eq(1400)]
        def result(ref):
            row=x[x.reference.eq(ref)]
            if len(row)!=1:
                raise ValueError('Missing paired result')
            item=row.iloc[0]
            if not 0<=item.wins<=14-item.ties<=14:
                raise ValueError('Invalid win count')
            return f'{item.wins}/14 ({item.mean_pp:+.2f})'
        rows.append({'Weight':title,'vs. ProbCover':result('probcover'),'vs. MaxHerding':result('maxherding'),
                     'vs. stronger of both':result('best2'),
                     'vs. original disagreement':result('pc_closer_every_vote') if fname!='locked' else '—'})
    return pd.DataFrame(rows)


def recheck(bank,case):
    st.subheader('Can two plausible labels explain disagreement?',anchor=False)
    st.caption('Five paired annotation draws at the selected asymmetric rate. Each cell gives strict wins over '
               '14 budgets and mean gain in pp. We take the higher reference for each draw and budget before '
               'averaging the five differences. The learning curves use the original draw separately.')
    st.dataframe(recheck_table(bank,case),hide_index=True,width='stretch')
