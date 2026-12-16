"""Isolate the new target weights and the effect of the first 100 images."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import mass_panel as mass, evidence_panel as ev

KEY = ev.KEY
KERNELS = {'mix':'Fixed 50/50 mix', 'pc':'ProbCover', 'pc100':'ProbCover · first 100 fixed',
           'mh':'MaxHerding', 'closer':'Disagreement · noisy labels'}
PEERS = ['agree_pair','diverse_pair']
PATHS = ['path_ratio','inverse_path']
NOISE = ['disagreement','available','equal_total','mix_disagreement','mix_available']
ARMS = PEERS + PATHS
NAMES = {**mass.NAMES,'agree_pair':'More agreement','diverse_pair':'More variety',
         'path_ratio':'Path ratio','inverse_path':'Inverse path ratio',
         'path_open':'Path coverage · no self','path_self':'Path coverage · with self',
         'disagreement':'Disagreement','available':'Available fraction','equal_total':'Equal contribution',
         'mix_disagreement':'Mix start · disagreement','mix_available':'Mix start · available',
         'wide_path':'Extended references + paths','with_npc':'Best of three + NPC'}
for m,color,point in [('agree_pair','#0065D2','diamond'),('diverse_pair','#B5127D','square'),
                      ('path_ratio','#1E8859','circle'),('inverse_path','#D23721','cross'),
                      ('path_open','#7453AC','triangle-up'),('path_self','#836400','triangle-down'),
                      ('disagreement','#A64B00','square'),('available','#0862BF','diamond'),
                      ('equal_total','#B5127D','cross'),('mix_disagreement','#008252','triangle-up'),
                      ('mix_available','#7538BA','circle'),('wide_path','#222844','star'),
                      ('with_npc','#7B3400','triangle-down')]:
    ev.plots.STYLES[NAMES[m]]=(color,'solid',point)


def read(name):
    return pd.read_csv(ev.ROOT/(name+'.csv'))


def add(frame,raw,methods,metric='one_nn'):
    part=raw[raw.method.isin(methods)]
    ev.verify(part,len(frame)*len(methods),metric)
    wide=part.pivot(index=KEY,columns='method',values=metric).reset_index()
    joined=frame.merge(wide,on=KEY,validate='one_to_one',how='left',suffixes=('','_check'))
    for m in methods:
        if m+'_check' in joined:
            np.testing.assert_allclose(joined[m],joined.pop(m+'_check'),atol=1.e-6)
    if joined[methods].isna().any().any():
        raise ValueError('Missing matched target weights')
    return joined


def paired():
    q,h=mass.view_data(*mass.data())
    original=read('view_volume_trials')
    shared=['now3','density3','instantf']
    runs=[]
    for stem,arms in [('peer_diversity',PEERS),('route_weight',PATHS)]:
        t=read(stem+'_trials')
        ev.verify(t,4900,'one_nn')
        replay=t[t.method.isin(shared)].merge(original,on=ev.PAIR,validate='one_to_one')
        if len(replay)!=2940:
            raise ValueError('Replayed fixed-mix selections differ')
        np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,atol=1.e-6)
        q=add(q,t,shared+arms)
        runs.append(t)
    mlp=read('peer_diversity_mlp')
    check=mlp.merge(runs[0],on=ev.PAIR,validate='one_to_one')
    if len(check)!=70:
        raise ValueError('The MLP and 1NN acquisitions differ')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    h=add(h,mlp,['agree_pair'],'cpu_mlp')
    path=read('path_control_trials')
    q=add(q,path,['path_self','path_open'])
    q['wide_path']=q[['extended','path_self','path_open']].max(axis=1)
    base=read('available_trials')
    start=read('available_mix_trials')
    noisy=pd.concat([base,start],ignore_index=True)
    q=add(q,noisy,['fine_pc',*NOISE])
    first=start[start.budget.eq(100)].assign(method='instantf').merge(runs[0],on=ev.PAIR,validate='many_to_one')
    if len(first)!=98 or not base.loc[base.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all():
        raise ValueError('Unexpected 100-image selection')
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1.e-6)
    direct=[read(stem+'_trials') for stem in ('peer_direct','route_direct')]
    if not pd.concat([*runs,noisy,path,*direct]).groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all():
        raise ValueError('Expected the same annotation vector in every arm')
    out={'mix':q,'closer':q}
    for k in ['pc','pc100','mh']:
        frame=q[q.bank.isin(ev.FOCUS)].drop(columns=ARMS+['unit'])
        one,two=[t[t.kernel.eq(k)] for t in direct]
        controls=one[one.method.eq('unit')].merge(two,on=ev.PAIR,validate='one_to_one')
        if len(controls)!=580:
            raise ValueError('Unpaired control acquisitions')
        frame=add(frame,one,['unit',*PEERS])
        frame=add(frame,two,['unit',*PATHS])
        np.testing.assert_allclose(frame.unit,frame.maxherding if k=='mh' else frame.fine_pc,atol=1.e-6)
        out[k]=frame
    return out,h


def matched(k,m):
    if k=='mix':return 'instantf'
    if k=='mh':return 'maxherding'
    if k=='closer':
        return {'disagreement':'fine_pc','mix_available':'available',
                'mix_disagreement':'disagreement'}.get(m,'disagreement')
    return 'fine_pc'


def noisy_heads(q):
    data=read('available_mlp')
    ev.verify(data,213,'cpu_mlp')
    published=read('available_published_replay')
    check=data[data.method.eq('published')].merge(published,on=[m for m in ev.PAIR if m!='method'],validate='one_to_one')
    if len(check)!=24:raise ValueError('Mismatched published U-Herding rerun')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    t=data.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    a=data.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    arms=[m for m in NOISE if m!='equal_total']+['maxherding','fine_pc','uherding','published']
    both=a.merge(q[KEY+[m for m in arms if m!='published']],on=KEY,validate='one_to_one',suffixes=('','_ref'))
    if len(both)!=24 or t[arms].isna().any().any():raise ValueError('Unpaired neural acquisitions')
    for m in arms:
        if m!='published':np.testing.assert_allclose(both[m],both[m+'_ref'],atol=1.e-6)
    t['originals']=t[['maxherding','uherding','published','fine_pc','previous_pc','native_pc']].max(axis=1)
    return t


def scorecard(frame,k,arms,c,metric,steps=14):
    data=frame[frame.condition.eq(c)&frame.budget.le(1400)]
    rows=[]
    for b,g in data.groupby('bank'):
        for m in arms:
            r=matched(k,m)
            if len(g)!=steps or g[m].isna().any():
                raise ValueError('Expected paired budgets for each comparison')
            row={'Dataset and features':ev.study.NAMES[b],'Weight':NAMES[m],'Parent':NAMES[r],
                 'vs. parent':ev.ui.record(g[m]-g[r]),'vs. best of three':ev.ui.record(g[m]-g.originals)}
            for ref,label in [('maxherding','MaxHerding'),('uherding','full U-Herding'),
                              ('published','published U-Herding'),('fine_pc','ProbCover'),
                              ('npc','NPC'),('with_npc','best incl. NPC'),('wide_path','extended + paths')]:
                if ref in g and g[ref].notna().all():
                    row['vs. '+label]=ev.ui.record(g[m]-g[ref])
            rows.append(row)
    if rows:
        st.markdown('**'+metric+(' · 100–1,400 labels**' if steps==14 else ' · 400, 800 and 1,400 labels**'))
        st.dataframe(pd.DataFrame(rows).fillna('—'),hide_index=True,width='stretch')


def intervals(frame,c):
    pin=read('peer_diversity_intervals')
    rows=[]
    for r in pin[pin.condition.eq(c)&pin.reference.ne('originals')].itertuples():
        g=frame[frame.bank.eq(r.bank)&frame.condition.eq(c)&frame.budget.le(1400)]
        ref='instantf' if r.reference=='instantf' else 'originals'
        delta=(g.agree_pair-g[ref]).round(6)
        assert len(delta)==14 and delta.gt(0).sum()==r.wins and abs(delta.mean()-r.gain)<1.e-6
        rows.append({'Dataset and features':ev.study.NAMES[r.bank],'Reference':NAMES[ref],
                     'Gain (pp)':f'{r.gain:+.3f}','95% interval (pp)':f'[{r.lower:+.3f}, {r.upper:+.3f}]'})
    if rows:
        st.markdown('**More agreement · uncertainty in the 1NN gain**')
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption('2,000 paired resamples of test images within classes. Each draw keeps all budgets for an image '
                   'together and chooses the strongest reference again. The intervals exclude training-pool and noise-draw variation.')


def diagnosis(b,c):
    t=read('available_diagnosis')
    if len(t)!=120 or t.duplicated(KEY+['method']).any():
        raise ValueError('Incomplete conflict diagnostic')
    np.testing.assert_allclose(t.one_nn,t.match-t.harm+t.rescue,atol=1.e-6)
    methods=['mix_disagreement','mix_available']
    paired=t[t.bank.eq(b)&t.condition.eq(c)&t.method.isin(methods)]
    if len(paired)!=6:raise ValueError('Expected three paired diagnostic budgets')
    cols={'conflict':'Nearby conflict','coverage':'Test coverage','exposed':'Wrong nearest label',
          'match':'True class matches','harm':'Lost to noise','rescue':'Lucky guesses','one_nn':'1NN','mlp':'MLP'}
    result=paired.groupby('method')[list(cols)].mean().loc[methods]
    result.index=[NAMES[m] for m in methods]
    result.loc['Change (pp)']=result.iloc[1]-result.iloc[0]
    st.markdown('**What changed with Available fraction?**')
    st.caption(ev.study.NAMES[b]+' · '+ev.cov.ui.condition_name(c)+' · average at 400, 800 and 1,400 labels. '
               'Both rows start with the same 100 images. True classes are used only after selection.')
    st.dataframe(result.rename(columns=cols).round(2),width='stretch')
    st.caption('Nearby conflict measures how often a labeled image has a different annotation in its ball. '
               'Wrong nearest label measures how often a test image uses a mislabeled neighbor. '
               '1NN accuracy equals true class matches minus matches lost to noise plus lucky guesses.')


def repeats(bank):
    if bank not in ev.FOCUS:return
    data=read('available_repeat_summary')
    t=data[data.bank.eq(bank)&data.condition.str.startswith('sym')]
    rows=[]
    for (panel,m,c),g in t.groupby(['panel','method','condition']):
        row={'Repeat check':panel,'Rule':NAMES[m],'Noise':ev.cov.ui.condition_name(c)}
        for r,title in [('disagreement','vs. disagreement'),('geometry','vs. two families'),
                        ('originals','vs. three families'),('with_npc','also include NPC')]:
            value=g[g.reference.eq(r)]
            if not value.empty:
                if len(value)!=1 or value.n.item()!=14:raise ValueError('Unpaired repeated condition')
                row[title]=f'{value.wins.item()}/14 ({value.mean_pp.item():+.2f})'
        rows.append(row)
    if len(rows)!=48:raise ValueError('Missing symmetric-noise repeats')
    st.markdown('**Symmetric noise repeats · '+ev.study.NAMES[bank]+'**')
    st.caption('At each budget, compare in the same noise draw, then average the paired gains across draws. '
               'All five repeats have MaxHerding and ProbCover. Two also have U-Herding and NPC. All three pools the original draw with these two. '
               'A dash means no matching comparison. Human annotations stay fixed across draws.')
    st.dataframe(pd.DataFrame(rows).fillna('—'),hide_index=True,width='stretch')


def page(view):
    sets,heads=paired()
    left,middle,right=st.columns([1.35,1.35,1])
    k=left.selectbox('Selector',list(KERNELS),format_func=KERNELS.get,key='peer_kernel')
    t=sets[k]
    banks=[b for b in ev.study.NAMES if b in set(t.bank)]
    b=middle.selectbox('Dataset and feature bank',banks,format_func=ev.study.NAMES.get,key='peer_bank')
    c=right.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='peer_case')
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    g=t[t.bank.eq(b)&t.condition.eq(c)].sort_values('budget')
    if k=='closer':heads=noisy_heads(t)
    h=heads[heads.bank.eq(b)&heads.condition.eq(c)].sort_values('budget')
    if k=='closer':
        arms=NOISE
        priority=['disagreement','available','mix_disagreement']
        st.caption('Compare Available fraction and Equal contribution with Disagreement. All three start with '
                   '100 ProbCover images. Mix start changes only those first 100. All labeled images train the same 1NN.')
    else:
        arms=ARMS
        priority=[matched(k,'agree_pair')]
        if k=='mix':
            st.caption('Compare More agreement with Fixed 50/50 mix to isolate one weight change. '
                       'Best of three takes the highest reference accuracy separately at each budget.')
        else:
            start='from an empty pool' if k=='pc' else 'after the same first 100 images'
            st.caption(f'Only the target weight changes, starting {start}. Both path ratios keep the original kernel. '
                       'Path coverage changes the neighborhood itself and uses a unit weight.')
    controls=['originals','maxherding','uherding','fine_pc','published','npc','with_npc','wide_path']
    options=list(dict.fromkeys(priority+controls+arms+(['both_scale'] if k=='mix' else [])))
    refs=[m for m in options if g[m].notna().any()]
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'peer_'+k)
        main=['originals','maxherding','uherding','fine_pc','published']
        if k=='closer' and len(h) and (ref is None or ref in h):
            neural=[m for m in NOISE if m in h]+main
            axis={m:names[m] for m in neural}
            axis['published']='U-Herding · published rerun'
            ev.plots.STYLES[axis['published']]=ev.plots.STYLES.get(names['published'],('#8642A1','solid','square'))
            ev.plot(h,axis,'cpu_mlp','CPU MLP',ref,h.budget.tolist())
            st.caption('Diagnostic at 400, 800 and 1,400 labels. The CPU MLP uses the published U-Herding rerun. '
                       'On ImageNet50 at 50% symmetric noise, that order differs from the archived 1NN control from 800 labels onward.')
        elif k=='mix' and len(h) and (ref is None or ref in h):
            neural=list(dict.fromkeys(['agree_pair','instantf','both_scale',*main]+([ref] if ref else [])))
            ev.plot(h,{m:names[m] for m in neural},'cpu_mlp','CPU MLP',ref,h.budget.tolist())
            st.caption('Matched 300-epoch MLP fits through 1,400 labels. Only More agreement advanced to MLP in this study.')
        else:
            st.caption('Only paired 1NN scores are available for this comparison.')
        extra={'mix':['both_scale'],'pc':['path_self','path_open'],'pc100':[],
               'closer':[],'mh':[]}[k]
        lines=list(dict.fromkeys([*arms,*priority,*extra,*main,'npc']+([ref] if ref else [])))
        pair=g[g[ref].notna()] if ref else g
        ev.plot(pair,{m:names[m] for m in lines if pair[m].notna().any()},
                'one_nn','Cosine 1NN',ref,pair.budget.tolist())
        st.caption('The three families are MaxHerding, U-Herding (published and full pool), and ProbCover '
                   'at the fixed radii. NPC uses AUM-retained labels with the same 1NN. Missing points stay blank.')
    with card:
        st.caption('Strict wins / paired budgets (mean gain in percentage points). Ties count toward the denominator. '
                   'Each row uses the selected noise condition. Extended adds NPC, TypiClust, calibrated ProbCover and path controls.')
        if k=='mix':scorecard(heads,k,['agree_pair'],c,'CPU MLP')
        if k=='closer' and len(h):
            scorecard(heads,k,[m for m in NOISE if m in h],c,'CPU MLP',3)
            st.caption('MLP comparisons use the published U-Herding rerun. On ImageNet50 at 50% symmetric noise the '
                       'last two MLP selections differ from those of the archived 1NN reference.')
        scorecard(t,k,arms,c,'Cosine 1NN')
        if k=='mix':intervals(t,c)
        if k=='closer':
            if len(h):diagnosis(b,c)
            repeats(b)
            st.caption('For Mix start rows, the parent is the same rule with a ProbCover start. '
                       'Choose Mix start · disagreement as the reference to isolate the new weight after a mix start.')
    st.caption('Exploratory study using a previous test-set radius sweep. One training pool and annotation draw '
               'per condition. CIFAR-100N uses its fixed human annotations separately. See Pseudocode → Target priors.')
