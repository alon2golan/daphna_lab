"""Target weights tested on the same ProbCover or MaxHerding acquisition code."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import peer_panel as prior, evidence_panel as ev

KEY=ev.KEY
READ=prior.read
STARTS={'pc':'ProbCover start','mix':'Fixed mix start','mh':'MaxHerding','margin':'Consensus margin'}
MARGINS=['both_tests','either_test']
PARENTS=['disagreement','available','mix_disagreement','mix_available']
NEW=['two_chances','uncovered_only','mix_two_chances','mix_uncovered_only']
GAUSSIAN=['ball_share','closer_share','disputed_share']
OLD=['maxherding','mh_disagreement','relative_votes']
NAMES={**prior.NAMES,'two_chances':'Two chances','uncovered_only':'Uncovered only',
       'both_tests':'Both thresholds','either_test':'Either threshold',
       'mix_two_chances':'Mix start · two chances','mix_uncovered_only':'Mix start · uncovered only',
       'ball_share':'Ball share','closer_share':'Closer share','disputed_share':'Disputed share',
       'mh_disagreement':'MaxHerding · disagreement','relative_votes':'Relative votes'}
COLORS=[('#C1196D','diamond'),('#007357','triangle-up'),('#D61754','diamond'),('#7836B0','triangle-down'),
        ('#006EB7','diamond'),('#A70F5A','circle'),('#007854','square'),('#975B0C','cross'),('#7542B7','triangle-up')]
for m,(color,mark) in zip(NEW+GAUSSIAN+OLD[1:]+MARGINS,COLORS+COLORS[:2]):
    ev.plots.STYLES[NAMES[m]]=(color,'solid',mark)


@st.cache_data(show_spinner=False,max_entries=1)
def data():
    q=prior.paired()[0]['closer']
    raw=READ('two_chances_trials')
    ev.verify(raw,7840,'one_nn')
    old=pd.concat([READ('available_trials'),READ('available_mix_trials')],ignore_index=True)
    same=raw.merge(old,on=ev.PAIR,validate='one_to_one')
    if len(same)!=3920 or not raw.changed.between(0,raw.budget-100).all():
        raise ValueError('Unmatched ProbCover or mix-start selections')
    np.testing.assert_allclose(same.one_nn_x,same.one_nn_y,atol=1.e-6)
    q=prior.add(q,raw,PARENTS+NEW)
    h=prior.noisy_heads(q)
    cpu=READ('two_chances_mlp')
    ev.verify(cpu,96,'cpu_mlp')
    join=cpu.merge(raw,on=ev.PAIR,validate='one_to_one')
    if len(join)!=96:raise ValueError('Expected the same 96 selections for the classifier check')
    np.testing.assert_allclose(join.one_nn_x,join.one_nn_y,atol=1.e-6)
    h=prior.add(h,cpu,NEW,'cpu_mlp')
    t=READ('ball_share_trials')
    ev.verify(t,3480,'one_nn')
    if not t.changed.between(0,t.budget-100).all():
        raise ValueError('MaxHerding warm start differs')
    if not pd.concat([t,raw]).groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all():
        raise ValueError('Mismatched annotation vectors')
    g=prior.add(q[q.bank.isin(ev.FOCUS)],t,OLD+GAUSSIAN)
    # The first batch is part of the experiment. Check it separately for every arm.
    for trials,arms in [(raw,[*NEW[:2],*PARENTS[:2]]),(raw,[*NEW[2:],*PARENTS[2:]]),(t,OLD+GAUSSIAN)]:
        first=trials[trials.method.isin(arms)&trials.budget.eq(100)]
        if not first.groupby(KEY).membership_key.nunique().eq(1).all():
            raise ValueError('First 100 images or annotation digests disagree')
    return q,h,g


@st.cache_data(show_spinner=False,max_entries=1)
def margin_data():
    frames,h=prior.paired()
    q=frames['closer']
    q=q[q.bank.isin(ev.FOCUS)&q.condition.isin(['clean','cifar100n'])]
    t=READ('margin_shape_trials')
    ev.verify(t,300,'one_nn')
    previous=READ('consensus_trials')
    check=t.merge(previous,on=ev.PAIR,validate='one_to_one')
    if len(check)!=100 or not t.changed.between(0,t.budget-100).all():
        raise ValueError('Margin control or first batch differs')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    q=prior.add(q,previous,['calibrated','consensus'])
    q=prior.add(q,t,['consensus',*MARGINS])
    cpu=READ('margin_shape_mlp')
    ev.verify(cpu,70,'cpu_mlp')
    check=t.merge(cpu,on=ev.PAIR,validate='one_to_one')
    winner=cpu.method.unique().item()
    if len(check)!=70 or winner not in MARGINS:
        raise ValueError('Classifier must evaluate the same selections')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    return q,prior.add(h,cpu,[winner],'cpu_mlp')


def controls(k):
    if k=='margin':
        return MARGINS,['calibrated','consensus']
    if k=='mh':
        return GAUSSIAN,OLD
    if k=='mix':
        return NEW[2:],PARENTS[2:]
    return NEW[:2],PARENTS[:2]


def scorecard(t,k,c,metric):
    arms,parents=controls(k)
    sparse=metric=='MLP' and k!='margin'
    rows=[]
    for b,g in t[t.condition.eq(c)&t.budget.le(1400)].groupby('bank'):
        expected=[400,800,1400] if sparse else list(range(100,1401,100))
        if sorted(g.budget)!=expected:raise ValueError('Missing diagnostic budgets')
        for m in arms:
            if m not in g:continue
            row={'Dataset and features':ev.study.NAMES[b],'Method':NAMES[m]}
            for r in list(dict.fromkeys([*parents,'originals','fine_pc','maxherding','uherding','published','with_npc','extended'])):
                if r not in g or g[r].isna().any():continue
                title={'originals':'Best of three','with_npc':'Also include NPC','extended':'Extended references',
                       'fine_pc':'ProbCover','published':'U-Herding · published'+(' rerun' if sparse else '')}.get(r,NAMES.get(r))
                row['vs. '+title]=ev.ui.record(g[m]-g[r])
            rows.append(row)
    if rows:
        st.markdown('**'+metric+(' · 400, 800 and 1,400 labels**' if sparse else ' · 100–1,400 labels**'))
        st.dataframe(pd.DataFrame(rows).fillna('—'),width='stretch',hide_index=True)


def page(view):
    a,b,c=st.columns([1.05,1.35,1])
    k=a.selectbox('Selector',list(STARTS),format_func=STARTS.get,key='chance_kernel')
    if k=='margin':
        frame,h=margin_data()
    else:
        q,h,gaussian=data()
        frame=gaussian if k=='mh' else q
    bank=b.selectbox('Dataset and feature bank',[x for x in ev.study.NAMES if x in set(frame.bank)],
                     format_func=ev.study.NAMES.get,key='chance_bank')
    cases=set(frame.loc[frame.bank.eq(bank),'condition'])
    case=c.selectbox('Noise condition',[v for v in ev.study.conditions(bank) if v in cases],
                     format_func=ev.cov.ui.condition_name,key='chance_case')
    g=frame[frame.bank.eq(bank)&frame.condition.eq(case)].sort_values('budget')
    net=h[h.bank.eq(bank)&h.condition.eq(case)].sort_values('budget')
    arms,parents=controls(k)
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[bank])}
    if k=='margin':
        winner=next(m for m in MARGINS if m in h)
        st.caption('Only the uncertainty multiplier changes. Both thresholds squares it. Either threshold '
                   'increases intermediate scores. Training validation selected '+NAMES[winner]+' for the CPU MLP.')
    elif k=='mh':
        st.caption('All lines in the Gaussian experiment start with the same 100 MaxHerding images. '
                   'Compare Ball share or Closer share to MaxHerding. Compare Disputed share to Relative votes.')
    else:
        st.caption('Each rule starts with the same 100 '+('ProbCover' if k=='pc' else 'fixed mix')+
                   ' images. Compare Two chances with Available fraction for the effect of one more neighbor. '
                   'Uncovered only stops counting targets as soon as they enter any selected ball.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    common=['originals','maxherding','fine_pc','uherding','published']
    with curves:
        refs=list(dict.fromkeys([parents[0] if k=='mh' else parents[1],*parents,*common,'npc','with_npc',*arms]))
        ref=ev.ui.reference(view,{m:names[m] for m in refs if g[m].notna().any()},'chances_'+k)
        lines=list(dict.fromkeys([*arms,*parents,*common]+([ref] if ref else [])))
        if k!='mh' and len(net) and (not ref or ref in net):
            legend={m:names[m] for m in lines if m in net}
            if k!='margin':
                legend['published']='U-Herding · published rerun'
                ev.plots.STYLES[legend['published']]=ev.plots.STYLES.get(names['published'],('#9B6600','solid','circle'))
            ev.plot(net,legend,'cpu_mlp','CPU MLP',ref,net.budget.tolist())
            st.caption('300 epochs on all observed labels.'+('' if k=='margin' else
                       ' The published U-Herding rerun differs from the archived 1NN order on ImageNet50 '
                       'at symmetric 50% from 800 labels onward.'))
        else:
            st.caption('This comparison has 1NN results only.')
        paired=g[g[ref].notna()] if ref else g
        ev.plot(paired,{m:names[m] for m in dict.fromkeys([*lines,'npc']) if paired[m].notna().any()},
                'one_nn','Cosine 1NN',ref,paired.budget.tolist())
        st.caption('Best of three takes the highest measured accuracy per budget among both U-Herding protocols, '
                   'MaxHerding and fixed ProbCover controls. NPC uses the AUM-retained set. Missing measurements stay blank.')
    with card:
        st.caption('Strict wins / paired budgets (mean gain in percentage points). Ties count in the denominator. '
                   'All rows use the selected noise condition. The extended set includes NPC, TypiClust, calibrated ProbCover and path controls.')
        if k!='mh' and len(net):scorecard(h,k,case,'MLP')
        scorecard(frame,k,case,'Cosine 1NN')
    st.caption('One annotation vector per setting. CIFAR-100N uses fixed human annotations. '
               'Radii were chosen in an earlier test sweep. See Pseudocode → Replacement chances.')
