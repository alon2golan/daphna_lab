"""Paired feature vote uncertainty, its ablations and original-kernel transfers."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import target_panel as previous
from vast_herding_dashboard_20261120 import direction_panel as ui, transfer_panel as study
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

KEY=ui.KEY
ROOT=study.ROOT
PAIR=KEY+['method','seed','annotation_sha256','membership_key']
FOCUS=['byol','simclr','imagenet50']
MAIN=['feature','times']
VOTES=['feature','ridge','count','effective']
DISCOUNTS=['times','boost','added']
TITLES={**previous.TITLES,'feature':'Feature votes','times':'Feature votes with discount',
        'count':'Count variance','effective':'Effective graph votes','ridge':'Ridge votes',
        'boost':'Bounded boost','added':'Added evidence'}
for key,color,point in [('feature','#00855F','diamond'),('times','#CE4300','circle'),
                        ('count','#365EB5','triangle-up'),('effective','#C30973','triangle-down'),
                        ('ridge','#855000','square'),('boost','#2E68BF','star'),('added','#B37A0A','triangle-up')]:
    plots.STYLES[TITLES[key]]=(color,'solid',point)
FILES={'pilot':400,'extend':80,'extra':800,'blend':300,'hold':80,'noisy':800}

def read(name):
    return pd.read_csv(ROOT/('evidence_'+name+'.csv'))

def verify(t,n,field):
    if (len(t)!=n or t.duplicated(KEY+['method']).any() or not t.seed.eq(0).all()
        or not t[field].between(0,100).all() or not t.membership_key.str.fullmatch('[0-9a-f]{64}').all()
        or not t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Incomplete or unpaired vote uncertainty measurements')

def paired():
    q,old=previous.paired()
    trials=[]
    for phase,n in FILES.items():
        t=read(phase+'_trials')
        verify(t,n,'one_nn')
        trials.append(t)
    t=pd.concat(trials,ignore_index=True)
    verify(t,sum(FILES.values()),'one_nn')
    scalar=pd.read_csv(ROOT/'cv_trials.csv').query('method=="scalar"')
    check=t.merge(scalar,on=KEY+['seed','annotation_sha256'],validate='many_to_one')
    first=check[check.budget.eq(100)]
    if (len(check)!=len(t) or not t.changed.between(0,t.budget-100).all()
        or not first.membership_key_x.eq(first.membership_key_y).all()
        or not t.groupby(KEY[:2]+['method']).size().eq(20).all()):
        raise ValueError('Missing reference histories or mismatched memberships')
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    wide=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=q.merge(wide,on=KEY,validate='one_to_one')
    if len(q)!=980 or q[MAIN].isna().any().any():raise ValueError('Incomplete noise grid')
    papers=pd.read_csv(ROOT/'direction_papers.csv').pivot(index=KEY,columns='method',values='one_nn')
    q=q.merge(papers.reset_index(),on=KEY,how='left',validate='one_to_one')
    ceiling=pd.read_csv(ROOT/'immediate_pc.csv')
    q=q.merge(ceiling[KEY+['any7']],on=KEY,validate='one_to_one')
    if len(q)!=980:raise ValueError('Incomplete radius controls')
    q['with_npc']=q[['originals','npc']].max(axis=1)
    q['extended']=q[['originals','with_npc','combined','pc_calibrated','typiclust']].max(axis=1)
    q['ci_ref']=q[['best3','mix_pc']].max(axis=1)
    q['budget_oracle']=q[['originals','any7']].max(axis=1)
    focus=q.bank.isin(FOCUS)&q.condition.isin(['clean','cifar100n'])
    for m in ['count','ridge','effective','boost','added']:
        if not q[m].notna().eq(focus).all():raise ValueError('Invalid pilot grid')
    original=pd.read_csv(ROOT/'cv_mlp.csv')
    neural=old[old.bank.isin(FOCUS)].copy()
    for file,m in [('mlp','feature'),('blend_mlp','times')]:
        head=read(file)
        verify(head,770,'cpu_mlp')
        hist=head.merge(original,on=PAIR,validate='one_to_one')
        new=head.merge(t[t.method.eq(m)],on=PAIR,validate='one_to_one')
        if len(hist)!=700 or len(new)!=70:raise ValueError('Incomplete neural comparison')
        np.testing.assert_allclose(hist.cpu_mlp_x,hist.cpu_mlp_y,atol=1e-6)
        np.testing.assert_allclose(new.one_nn_x,new.one_nn_y,atol=1e-6)
        neural=neural.merge(new[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':m}),on=KEY,validate='one_to_one')
    held=read('hold_mlp')
    verify(held,616,'cpu_mlp')
    reuse=held.merge(original,on=PAIR,validate='one_to_one')
    extra=held.merge(t[t.method.eq('times')],on=PAIR,validate='one_to_one')
    if len(reuse)!=560 or len(extra)!=56:raise ValueError('Incomplete additional neural runs')
    np.testing.assert_allclose(reuse.cpu_mlp_x,reuse.cpu_mlp_y,atol=1e-6)
    np.testing.assert_allclose(extra.one_nn_x,extra.one_nn_y,atol=1e-6)
    secondary=old[~old.bank.isin(FOCUS)].merge(extra[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'times'}),on=KEY,validate='one_to_one')
    neural=pd.concat([neural,secondary],ignore_index=True)
    noisy=pd.concat([read('noise_mlp'),read('noise_product')],ignore_index=True)
    verify(noisy,144,'cpu_mlp')
    match=noisy.merge(t,on=PAIR,validate='one_to_one')
    orig=noisy.merge(pd.read_csv(ROOT/'noise_mlp.csv'),on=PAIR,validate='one_to_one')
    parent=noisy.merge(scalar,on=PAIR,validate='one_to_one')
    if len(match)!=48 or len(orig)!=72 or len(parent)!=24:raise ValueError('Missing noisy MLP pairs')
    for a in [match,orig,parent]:np.testing.assert_allclose(a.one_nn_x,a.one_nn_y,atol=1e-6)
    np.testing.assert_allclose(orig.cpu_mlp_x,orig.cpu_mlp_y,atol=1e-6)
    a=noisy.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    human=a[a.condition.eq('cifar100n')].merge(neural,on=KEY,validate='one_to_one')
    for m in ('feature','times','scalar','fine_pc','maxherding','uherding'):
        np.testing.assert_allclose(human[m+'_x'],human[m+'_y'],atol=1e-6)
    a=a[a.condition.ne('cifar100n')].copy()
    a['originals']=a[['maxherding','uherding','fine_pc']].max(axis=1,skipna=False)
    if len(human)!=6 or len(a)!=18 or len(neural)!=126:raise ValueError('Unexpected MLP conditions')
    return q,pd.concat([neural,a],ignore_index=True)

def control_panel(q):
    t=read('direct_trials')
    unit=pd.read_csv(ROOT/'direct_trials.csv').query('method=="unit"')
    if len(t)!=280 or not t.seed.eq(0).all() or not t.one_nn.between(0,100).all():
        raise ValueError('Invalid original-kernel measurements')
    checks=unit.merge(t,on=KEY+['kernel','seed','annotation_sha256'],validate='one_to_one')
    first=checks[checks.budget.eq(100)]
    if (len(checks)!=280 or len(first)!=14 or not first.membership_key_x.eq(first.membership_key_y).all()
        or not checks.changed_y.between(0,checks.budget-100).all()):
        raise ValueError('Invalid kernel comparison')
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    pairs=checks.rename(columns={'one_nn_x':'unit','one_nn_y':'feature'})
    d=pairs[KEY+['kernel','unit','feature']].merge(q[KEY+['maxherding','fine_pc','originals']],on=KEY,validate='many_to_one')
    np.testing.assert_allclose(d.unit,np.where(d.kernel.eq('mh'),d.maxherding,d.fine_pc),atol=1e-6)
    product=read('product_trials')
    checks=unit.merge(product,on=KEY+['kernel','seed','annotation_sha256'],validate='one_to_one')
    first=checks[checks.budget.eq(100)]
    if (len(product)!=280 or len(checks)!=280 or not product.one_nn.between(0,100).all()
        or not product.method.eq('times').all() or not first.membership_key_x.eq(first.membership_key_y).all()
        or not product.changed.between(0,product.budget-100).all()):
        raise ValueError('Invalid product comparison')
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    d=d.merge(product[KEY+['kernel','one_nn']].rename(columns={'one_nn':'times'}),on=KEY+['kernel'],validate='one_to_one')
    scalar=pd.read_csv(ROOT/'direct_trials.csv').query('method=="scalar"')
    d=d.merge(scalar[KEY+['kernel','one_nn']].rename(columns={'one_nn':'scalar'}),on=KEY+['kernel'],validate='one_to_one')
    if len(d)!=280:raise ValueError('Missing unit or scalar histories')
    s=q[q.condition.isin(['clean','cifar100n'])][KEY+['unit','scalar','feature','times','originals']].assign(kernel='shared')
    return pd.concat([d,s],ignore_index=True)

def available(t,arms):
    return [m for m in arms if len(t) and m in t and t[m].notna().all()]

def summary(q,heads,c,arms):
    rows=[]
    for bank,p in q[q.condition.eq(c)].groupby('bank'):
        t=p[p.budget.le(1400)]
        h=heads[heads.bank.eq(bank)&heads.condition.eq(c)]
        for m in available(t,arms):
            row={'Dataset and features':study.NAMES[bank],'Weight':TITLES[m]}
            for a,label in [('originals','three refs'),('scalar','batch discount'),('now3','immediate')]:
                row['1NN · '+label]=ui.record(t[m]-t[a])
                row['MLP · '+label]=ui.record(h[m]-h[a]) if len(available(h,[m,a]))==2 else '—'
            row['1NN · add NPC']=ui.record(t[m]-t.with_npc)
            row['1NN · extended']=ui.record(t[m]-t.extended)
            row['1NN · 100–2,000']=ui.record(p[m]-p.originals)
            rows.append(row)
    return pd.DataFrame(rows)

def plot(frame,names,metric,title,ref,steps):
    t=frame.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name=metric)
    plots.draw(t,names,{title:metric},ref,'evidence_'+metric,steps)

def score(t):
    rows=[]
    for k,m in t.groupby('kernel'):
        for b,u in m.groupby('bank'):
            g=u[u.budget.le(1400)]
            for m in MAIN:
                rows.append({'Dataset and features':study.NAMES[b],'Kernel':previous.BASES[k],'Weight':TITLES[m],
                             'vs. unit weight':ui.record(g[m]-g.unit),
                             'vs. batch discount':ui.record(g[m]-g.scalar),
                             'vs. three refs':ui.record(g[m]-g.originals),
                             'vs. unit · 100–2,000':ui.record(u[m]-u.unit)})
    return pd.DataFrame(rows)

def page(view):
    left,right=st.columns([1.25,1])
    b=cov.BANKS[left.selectbox('Dataset and feature bank',list(cov.BANKS),key='ev_bank')]
    c=right.selectbox('Noise condition',study.conditions(b),format_func=cov.ui.condition_name,key='ev_case')
    measured=previous.measured(c)
    options=['Feature votes']
    options.append('Vote follow-ups')
    if b in FOCUS:options.append('Immediate product')
    if measured and b in FOCUS:options.extend(['Vote formula','Coverage discount'])
    if measured:options.append('Original kernels')
    group=st.selectbox('Comparison',options,key='ev_group')
    if group=='Immediate product':
        from vast_herding_dashboard_20261120 import supported_panel
        supported_panel.page(view,b,c)
        return
    q,heads=paired()
    if b=='byol' and measured and group not in ('Original kernels','Vote follow-ups'):
        st.caption('This earlier MLP comparison uses ProbCover at 0.60. Choose Vote follow-ups for the additional '
                   '0.65 control and the stricter comparison.')
    if group=='Vote follow-ups':
        from vast_herding_dashboard_20261120 import vote_panel
        vote_panel.page(q,heads,b,c,view)
        return
    if group=='Original kernels':
        data=control_panel(q)
        data=data[data.condition.eq(c)]
        keys=[k for k in previous.BASES if k in data[data.bank.eq(b)].kernel.values]
        k=st.selectbox('Selector',keys,format_func=previous.BASES.get,key='ev_kernel')
        names={'unit':previous.BASES[k] if k!='shared' else TITLES['unit'],**{m:TITLES[m] for m in ['scalar',*MAIN]}}
        curves,card=st.tabs(['Learning curves','Scorecard'])
        with curves:
            ref=ui.reference(view,names,'ev_kernel')
            st.caption('Each pair uses exactly the same kernel and first 100 images. Only the target weight changes. '
                       f'The fixed ProbCover radius here is {study.FINE[b]:.3f}.')
            plot(data[data.bank.eq(b)&data.kernel.eq(k)].sort_values('budget'),names,'one_nn','Cosine 1NN',ref,cov.BUDGETS)
        with card:
            st.caption('Strict wins / paired budgets (mean gain in points). The first three comparisons use 100–1,400 labels.')
            st.dataframe(score(data),hide_index=True,width='stretch')
        return
    arms={'Feature votes':MAIN,'Vote formula':VOTES,'Coverage discount':['feature',*DISCOUNTS]}[group]
    t=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    h=heads[heads.bank.eq(b)&heads.condition.eq(c)].sort_values('budget')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        common=['scalar','maxherding','uherding','fine_pc']
        if len(h) and h.now3.notna().all():common+=['now3','unit']
        ref=ui.reference(view,{m:TITLES[m] for m in common},'evidence')
        st.caption('Batch discount is the matched control. All shared-vote arms start with the same 100 images. '
                   'Only the target weight changes. The immediate discount also changes the timing of updates.')
        if len(h):
            steps=sorted(h.budget.unique().tolist())
            if len(steps)==3:st.caption('The noisy MLP screen measured only 400, 800 and 1,400 labels.')
            plot(h,{m:TITLES[m] for m in common+available(h,arms)},'cpu_mlp','MLP · 300 epochs',ref,steps)
        more=['now3','unit','npc']+(['published'] if t.published.notna().any() else [])
        plot(t,{m:TITLES[m] for m in common+more+arms},'one_nn','Cosine 1NN',ref,cov.BUDGETS)
        st.caption(f'The fixed ProbCover comparison uses radius {study.FINE[b]:.3f}. '
                   'Only measured curves are shown. The 1NN head includes AUM-filtered NPC and released U-Herding where available.')
    with card:
        st.subheader('Paired accuracy changes',anchor=False)
        st.caption('Strict wins / budgets (mean change in points). Three refs uses the strongest of MaxHerding, '
                   'classifier U-Herding and fixed ProbCover at each budget. The 1NN comparison includes released '
                   'U-Herding where available. Extended adds NPC, six Fermat settings and, where available, TypiClust '
                   'and calibrated ProbCover. MLP uses full-pool U-Herding. The usual range is '
                   '100–1,400. Synthetic MLP uses three checks at 20% and 50% symmetric noise. Dashes mean unmeasured.')
        st.dataframe(summary(q,heads,c,arms),hide_index=True,width='stretch')
        if group=='Feature votes':
            st.subheader('Symmetric noise · 20–50% with 1NN',anchor=False)
            st.caption('Each rate has 14 budgets. Human labels are separate in the noise selector.')
            rows=[]
            for bank,a in q[q.budget.le(1400)&q.condition.str.startswith('sym')].groupby('bank'):
                for m in MAIN:
                    row={'Dataset and features':study.NAMES[bank],'Weight':TITLES[m]}
                    for n in (20,30,40,50):
                        r=a[a.condition.eq('sym'+str(n))]
                        row[str(n)+'%']=ui.record(r[m]-r.originals)
                    row['All rates']=ui.record(a[m]-a.originals)
                    rows.append(row)
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
            if measured:
                ci=read('intervals')
                rows=[]
                for (bank,m),part in ci[ci.condition.eq(c)].groupby(['bank','method']):
                    row={'Dataset and features':study.NAMES[bank],'Weight':TITLES[m]}
                    for ref,label in [('best3','Fixed refs'),('scalar','Batch discount')]:
                        v=part.set_index('reference').loc[ref]
                        sub=q[q.bank.eq(bank)&q.condition.eq(c)&q.budget.le(1400)]
                        np.testing.assert_allclose((sub[m]-sub[ref]).mean(),v.mean_pp,atol=1e-6)
                        row[label]=f'{v.mean_pp:+.2f} [{v.lower:+.2f}, {v.upper:+.2f}]'
                    rows.append(row)
                st.subheader('1NN · paired intervals',anchor=False)
                st.caption('Mean gain [95% interval] from 5,000 resamples by class. Each test image keeps its entire '
                           'budget history. Fixed refs includes full-pool U-Herding, MaxHerding and fixed ProbCover. '
                           'The intervals exclude the effects of model selection and training seeds.')
                st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        else:
            validation=read('validation')
            verify(validation,770,'one_nn')
            d=validation[validation.bank.eq(b)&validation.condition.eq(c)]
            rows=[]
            for m in arms:
                row={'Weight':TITLES[m]}
                for field,label in [('one_nn','1NN'),('linear','Linear ridge'),('prototype','Cosine class means')]:
                    s=d.pivot(index='budget',columns='method',values=field)
                    row[label]=ui.record(s[m]-s.scalar)
                rows.append(row)
            st.subheader('Validation · vs. batch discount',anchor=False)
            st.caption('Held-out training images. The shortlist used the worst clean feature bank, giving equal weight '
                       'to 1NN and linear ridge. MLP results above are separate fits on the frozen orders.')
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
