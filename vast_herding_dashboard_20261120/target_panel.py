"""One-weight tests on the fixed three-ball kernel. All selectors share the first 100."""
import numpy as np
import pandas as pd
import streamlit as st
from vast_herding_dashboard_20261120 import transfer_panel as study, direction_panel as ui
from vast_herding_dashboard_20261120 import covherding as cov, covherding_followup as plots

KEY=ui.KEY
ROOT=study.ROOT
TITLES={
    'unit':'Unit weight','scalar':'Batch discount','now3':'Immediate discount',
    'leading':'Leading class','lead':'Lead over runner-up','tail':'Disagreeing share',
    'stop':'Unit weight after 100','guard':'First-batch check','pending':'Leading class + pending images',
    'blend':'Volume blend','cap':'Volume cap',
    'match':'Match-adjusted count','smoothed':'Smoothed mismatch','mismatch':'Mismatch alone',
    'maxherding':'MaxHerding','uherding':plots.HUMAN['uherding'],'fine_pc':'ProbCover · fixed sweep',
    'published':plots.HUMAN['released_uherding'],'npc':plots.HUMAN['npc']}
GROUPS={'Class votes':['leading','lead','tail'],'Volume correction':['leading','blend','cap'],
        'Nearest match':['match','smoothed','mismatch']}
for key,color,point in [
    ('scalar','#773AB1','square'),('unit','#738603','star'),('now3','#9B2364','cross'),
    ('leading','#027255','diamond'),('lead','#D35C00','circle'),('tail','#3378AA','triangle-up'),
    ('stop','#7A40B4','square'),('pending','#D35C00','circle'),('guard','#027255','diamond'),
    ('blend','#D35C00','circle'),('cap','#3378AA','triangle-up'),('match','#027255','diamond'),
    ('smoothed','#D35C00','circle'),('mismatch','#3378AA','triangle-up')]:
    plots.STYLES[TITLES[key]]=(color,'solid',point)
plots.STYLES[TITLES['fine_pc']]=plots.STYLES['ProbCover']

def measured(arm):
    return arm in ('clean','cifar100n')

def paired():
    keys=KEY+['seed','annotation_sha256','membership_key']
    controls=study.read_scores()
    base=pd.read_csv(ROOT/'mix_raw.csv').query('geometry=="average3"').copy()
    base['method']=base.method.replace({'directed':'unit','binary':'mix_pc'})
    shared=base[base.method.isin(['unit','scalar'])]
    wide=base.pivot(index=KEY,columns='method',values='one_nn')
    refs=controls[KEY+['maxherding','uherding','fine_pc','best3','npc','published','combined']].merge(
        wide,on=KEY,validate='one_to_one')
    now=pd.read_csv(ROOT/'immediate_raw.csv').query('geometry=="now3" and method=="scalar"')
    refs=refs.merge(now[KEY+['one_nn']].rename(columns={'one_nn':'now3'}),on=KEY,validate='one_to_one')
    refs['originals']=refs[['best3','published']].max(axis=1)
    refs['matched']=refs[['originals','mix_pc']].max(axis=1,skipna=False)
    trials=pd.read_csv(ROOT/'cv_trials.csv')
    nearest=pd.read_csv(ROOT/'match_trials.csv')
    for t,total in [(trials,4460),(nearest,4900)]:
        if (len(t)!=total or t.duplicated(KEY+['method']).any() or not t.seed.eq(0).all()
            or not t.one_nn.between(0,100).all() or not t.changed.between(0,t.budget-100).all()
            or not t.membership_key.str.fullmatch('[0-9a-f]{64}').all()
            or not t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
            or not t[t.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()
            or not t.groupby(KEY[:2]+['method']).size().eq(20).all()):
            raise ValueError('Missing or unpaired target-weight orders')
        check=t.merge(shared,on=keys+['method'],validate='one_to_one')
        if len(check)!=1960:raise ValueError('Incorrect control membership or annotator')
        np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    arms=pd.concat([trials,nearest],ignore_index=True)
    arms=arms[~arms.method.isin(['unit','scalar'])]
    q=refs.merge(arms.pivot(index=KEY,columns='method',values='one_nn'),on=KEY,validate='one_to_one')
    if len(q)!=980:raise ValueError('Incomplete 1NN histories')
    for m in ['tail','blend','cap']:
        if not q[m].notna().eq(q.condition.isin(['clean','cifar100n'])).all():
            raise ValueError('Incomplete pilot coverage')
    if q[['leading','lead','match','smoothed','mismatch']].isna().any().any():
        raise ValueError('Incomplete synthetic comparisons')
    heads=pd.read_csv(ROOT/'cv_mlp.csv')
    if (len(heads)!=1260 or heads.duplicated(KEY+['method']).any() or not heads.seed.eq(0).all()
        or not heads.cpu_mlp.between(0,100).all() or not heads.groupby(KEY).method.nunique().eq(10).all()):
        raise ValueError('Incomplete MLP histories')
    overlap=heads.merge(trials,on=keys+['method'],validate='one_to_one')
    if len(overlap)!=378:raise ValueError('Unverified MLP membership')
    np.testing.assert_allclose(overlap.one_nn_x,overlap.one_nn_y,atol=1e-6)
    hist=pd.read_csv(ROOT/'immediate_mlp.csv')
    previous=heads.merge(hist,on=keys+['method'],validate='one_to_one')
    if len(previous)!=882:raise ValueError('Unmatched original MLP histories')
    np.testing.assert_allclose(previous.cpu_mlp_x,previous.cpu_mlp_y,atol=1e-6)
    mlp=heads.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index().rename(columns={'mix_unit':'unit'})
    mlp['originals']=mlp[['pc','maxherding','uherding','fine_pc']].max(axis=1,skipna=False)
    mlp['matched']=mlp[['originals','mix_ball']].max(axis=1,skipna=False)
    return q,mlp

def validation():
    data=[]
    for f,n in [('cv_validation',630),('cv_volume_validation',504),('match_validation',630)]:
        t=pd.read_csv(ROOT/(f+'.csv'))
        if len(t)!=n or t.duplicated(KEY+['method']).any() or not t.budget.isin(plots.HORIZON).all():
            raise ValueError('Incomplete validation pilot')
        if data:
            controls=t[t.method.isin(['scalar','unit'])]
            check=controls.merge(data[0],on=KEY+['method'],validate='one_to_one')
            if len(check)!=252:raise ValueError('Validation control missing')
            for field in ('one_nn','prototype'):
                np.testing.assert_allclose(check[field+'_x'],check[field+'_y'],atol=1e-6)
            t=t[~t.method.isin(['scalar','unit'])]
        data.append(t)
    return pd.concat(data,ignore_index=True)

def summary(q,mlp,condition,arms):
    rows=[]
    for b,part in q[q.condition.eq(condition)].groupby('bank'):
        first=part[part.budget.le(1400)]
        head=mlp[mlp.condition.eq(condition)&mlp.bank.eq(b)]
        for m in arms:
            if first[m].isna().all():continue
            if len(first)!=14 or len(part)!=20:raise ValueError('Missing comparison')
            row={'Dataset and features':study.NAMES[b],'Weight':TITLES[m]}
            for k,label in [('originals','Three refs'),('scalar','Batch'),('matched','With parent')]:
                row['1NN · '+label]=ui.record(first[m]-first[k])
                row['MLP · '+label]=ui.record(head[m]-head[k]) if len(head) and m in head else '—'
            row['1NN · vs. NPC']=ui.record(first[m]-first.npc)
            row['1NN · vs. immediate']=ui.record(first[m]-first.now3)
            row['1NN · 100–2,000']=ui.record(part[m]-part.best3)
            rows.append(row)
    return pd.DataFrame(rows)

def diagnostics(d,bank,condition,arms):
    t=d[d.bank.eq(bank)&d.condition.eq(condition)]
    rows=[]
    for m in arms:
        row={'Weight':TITLES[m]}
        for key,label in [('one_nn','Validation 1NN'),('prototype','Validation cosine prototypes')]:
            a=t.pivot(index='budget',columns='method',values=key)
            row[label]=ui.record(a[m]-a.scalar)
        rows.append(row)
    return pd.DataFrame(rows)

def page(view,b,c,curves,card):
    group=st.selectbox('Weight comparison',([*GROUPS,'Original kernels'] if measured(c) else ['Class votes','Nearest match'])+['Within batch'],
                       key='target_group')
    q,mlp=paired()
    if group=='Original kernels':return kernel_view(q,view,b,c,curves,card)
    if group=='Within batch':return within_batch(q,mlp,view,b,c,curves,card)
    arms=GROUPS[group]
    t=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
    head=mlp[mlp.bank.eq(b)&mlp.condition.eq(c)].sort_values('budget')
    show=[m for m in arms if t[m].notna().all()]
    neural=[m for m in show if m in head and len(head)]
    refs=['scalar','maxherding','uherding','fine_pc','unit','now3']
    with curves:
        ref=ui.reference(view,{m:TITLES[m] for m in refs},'targets')
        st.caption('The batch discount is the matched control. Each rule has the same kernel, first 100 images '
                   'and 100-image batches. Only the weight changes. The immediate rule updates after every selection.')
        def plot(frame,methods,metric,label,budgets):
            raw=frame.melt(id_vars='budget',value_vars=methods,var_name='method',value_name=metric)
            names={k:TITLES[k] for k in methods}
            plots.draw(raw,names,{label:metric},ref,'targets_'+metric,budgets)
        if neural:
            plot(head,refs+neural,'cpu_mlp','MLP · 300 epochs',plots.HORIZON)
        more=['npc']+(['published'] if t.published.notna().any() else [])
        plot(t,refs+more+show,'one_nn','Cosine 1NN',cov.BUDGETS)
        st.caption(f'Fixed ProbCover radius {study.FINE[b]:.3f}. The 1NN comparison includes NPC’s AUM filter and '
                   'released U-Herding where verified. Curves stop at the last paired measurement.')
        if len(neural)!=len(show):
            st.caption('MLP is available for Leading class and Lead over runner-up on clean data and CIFAR-100N. '
                       'The other weights are 1NN pilots.')
    with card:
        st.subheader('Change in accuracy across feature banks',anchor=False)
        st.caption('Strict wins / 14 budgets (mean change in points). Three refs uses the strongest MaxHerding, '
                   'U-Herding and fixed ProbCover at each budget. 1NN includes the released U-Herding where measured. '
                   'Batch is the same kernel with the previous discount. With parent adds ordinary three-ball coverage. '
                   'The 20-budget column uses fixed ProbCover, MaxHerding and full-pool U-Herding. A dash means unmeasured.')
        st.dataframe(summary(q,mlp,c,show),hide_index=True,width='stretch')
        if measured(c):
            st.subheader('Validation pilot · change from batch discount',anchor=False)
            st.dataframe(diagnostics(validation(),b,c,show),hide_index=True,width='stretch')
            st.caption('The class prototype column was used for screening only. Neural results above are actual fitted MLPs.')

def direct(q):
    d=pd.read_csv(ROOT/'direct_trials.csv')
    if (len(d)!=1120 or d.duplicated(KEY+['kernel','method']).any() or not d.seed.eq(0).all()
        or not d.one_nn.between(0,100).all() or not d.changed.between(0,d.budget-100).all()
        or not d.groupby(KEY+['kernel']).method.nunique().eq(4).all()
        or not d[d.budget.eq(100)].groupby(KEY+['kernel']).membership_key.nunique().eq(1).all()):
        raise ValueError('Unmatched kernel transfer')
    archive=pd.read_csv(ROOT/'cv_trials.csv')
    first=archive[archive.method.eq('unit')][KEY+['annotation_sha256']]
    if len(d.merge(first,on=KEY+['annotation_sha256'],validate='many_to_one'))!=len(d):
        raise ValueError('Inconsistent annotation vectors')
    parts=[]
    for k,m in [('pc','fine_pc'),('mh','maxherding')]:
        t=d[d.kernel.eq(k)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        a=q[q.condition.isin(['clean','cifar100n'])]
        if k=='mh':a=a[a.bank.isin(['byol','simclr','imagenet50'])]
        check=t.merge(a[KEY+[m,'originals']],on=KEY,validate='one_to_one')
        if len(t)!=len(a) or len(check)!=len(a) or t.isna().any().any():
            raise ValueError('Missing transfer history')
        np.testing.assert_allclose(check.unit,check[m],atol=1e-6)
        parts.append(check.assign(kernel=k))
    common=q[q.condition.isin(['clean','cifar100n'])][KEY+['originals','unit','scalar','leading','lead']]
    return pd.concat([*parts,common.assign(kernel='shared')],ignore_index=True)

BASES={'mh':'MaxHerding','pc':'ProbCover','shared':'Three radii · shared votes'}
def kernel_table(data,c):
    rows=[]
    for (bank,k),t in data[data.condition.eq(c)&data.budget.le(1400)].groupby(['bank','kernel']):
        if len(t)!=14:raise ValueError('Missing budget')
        rows.append({'Dataset and features':study.NAMES[bank],'Selector':BASES[k],
                     **{TITLES[m]:ui.record(t[m]-t.unit) for m in ('scalar','leading','lead')},
                     'Leading class vs. three':ui.record(t.leading-t.originals),
                     'Margin vs. three':ui.record(t.lead-t.originals)})
    return pd.DataFrame(rows)

def kernel_view(q,view,b,c,curves,card):
    d=direct(q)
    s=d[d.bank.eq(b)&d.condition.eq(c)]
    options={k:v for k,v in BASES.items() if k in s.kernel.values}
    k=st.selectbox('Selector',list(options),format_func=options.get,key='target_base')
    t=s[s.kernel.eq(k)].sort_values('budget')
    names={'unit':{'mh':'MaxHerding','pc':'ProbCover','shared':TITLES['unit']}[k],
           **{m:TITLES[m] for m in ('scalar','leading','lead')}}
    with curves:
        ref=ui.reference(view,names,'target_base')
        st.caption('Exactly the same kernel, first 100 selected images, annotations and 1NN classifier in each group. '
                   'Only the target weight changes. Ordinary ProbCover uses its best previously measured fixed radius '
                   f'({study.FINE[b]:.3f} for this bank). The Gaussian replay is available for BYOL, SimCLR and ImageNet50.')
        long=t.melt(id_vars='budget',value_vars=list(names),var_name='method',value_name='one_nn')
        plots.draw(long,names,{'Cosine 1NN':'one_nn'},ref,'target_direct_'+k,cov.BUDGETS)
    with card:
        st.subheader('Which weights transfer to another selector?',anchor=False)
        st.caption('The first three result columns compare each weight to unit weight on exactly that selector. '
                   'The final two compare to the strongest original MaxHerding, U-Herding and fixed ProbCover '
                   'in each of 14 budgets. Strict wins and mean gain in points.')
        st.dataframe(kernel_table(d,c),hide_index=True,width='stretch')

def checked_guard(q,mlp):
    guard=pd.read_csv(ROOT/'pending_extension.csv')
    subset=pd.read_csv(ROOT/'pending_trials.csv')
    net=pd.read_csv(ROOT/'pending_mlp.csv')
    keys=KEY+['annotation_sha256','membership_key','seed']
    for frame,n in [(guard,980),(subset,540),(net,126)]:
        if (len(frame)!=n or frame.duplicated(KEY+(['method'] if 'method' in frame else [])).any()
            or not frame.one_nn.between(0,100).all() or not frame.correct.between(0,100).all()
            or not frame.changed.between(0,frame.budget-100).all() or not frame.seed.eq(0).all()
            or not frame.groupby(KEY[:2]).correct.nunique().eq(1).all()):
            raise ValueError('Invalid first-batch histories')
    raw=pd.read_csv(ROOT/'immediate_raw.csv').query('geometry=="now3" and method=="scalar"')
    if len(raw.merge(guard,on=KEY+['annotation_sha256','seed'],validate='one_to_one'))!=980:
        raise ValueError('Changed annotations')
    reused=guard[guard.correct.le(50)|guard.budget.eq(100)]
    check=reused.merge(raw,on=keys,validate='one_to_one')
    if len(check)!=len(reused) or reused.changed.any():raise ValueError('Incorrect control reuse')
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    same=subset[subset.method.eq('guard')].merge(guard,on=keys+['correct','changed'],validate='one_to_one')
    f=net.merge(guard,on=keys+['correct','changed'],validate='one_to_one')
    if len(same)!=180 or len(f)!=126 or not net.cpu_mlp.between(0,100).all():
        raise ValueError('Unverified first-batch memberships')
    for a in (same,f):np.testing.assert_allclose(a.one_nn_x,a.one_nn_y,atol=1e-6)
    raw2=subset.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    if raw2.isna().any().any():raise ValueError('Missing pending control')
    s=q.merge(guard[KEY+['correct','one_nn']].rename(columns={'one_nn':'guard'}),on=KEY,validate='one_to_one')
    s=s.merge(raw2[KEY+['pending']],on=KEY,how='left',validate='one_to_one')
    x=s[s.pending.notna()]
    np.testing.assert_allclose(x.guard,np.where(x.correct.gt(50),x.pending,x.now3),atol=1e-6)
    heads=mlp.merge(net[KEY+['correct','cpu_mlp']].rename(columns={'cpu_mlp':'guard'}),on=KEY,validate='one_to_one')
    if len(s)!=980 or len(heads)!=126 or len(x)!=180:raise ValueError('Incomplete guarded results')
    z=heads[heads.correct.le(50)|heads.budget.eq(100)]
    np.testing.assert_allclose(z.guard,z.now3,atol=1e-6)
    stop=pd.read_csv(ROOT/'pending_stop.csv')
    paired_stop=stop.merge(raw,on=KEY+['seed','annotation_sha256'],validate='one_to_one')
    first=paired_stop[paired_stop.budget.eq(100)]
    if (len(stop)!=980 or len(paired_stop)!=980 or len(first)!=49
        or not first.membership_key_x.eq(first.membership_key_y).all()
        or not stop.one_nn.between(0,100).all() or not stop.changed.between(0,stop.budget-100).all()):
        raise ValueError('Unpaired unit control after 100')
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    s=s.merge(stop[KEY+['one_nn']].rename(columns={'one_nn':'stop'}),on=KEY,validate='one_to_one')
    stopped_net=pd.read_csv(ROOT/'pending_stop_net.csv')
    link=stopped_net.merge(stop,on=keys,validate='one_to_one')
    if (len(stopped_net)!=14 or len(link)!=14 or not link.bank.eq('imagenet50').all()
        or not link.condition.eq('clean').all() or sorted(link.budget)!=list(plots.HORIZON)
        or not link.cpu_mlp.between(0,100).all()):
        raise ValueError('Unverified neural control after 100')
    np.testing.assert_allclose(link.one_nn_x,link.one_nn_y,atol=1e-6)
    heads=heads.merge(link[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'stop'}),on=KEY,how='left',validate='one_to_one')
    ci=pd.read_csv(ROOT/'pending_ci.csv')
    s['ci_ref']=s[['best3','mix_pc']].max(axis=1,skipna=False)
    measures=s[s.budget.le(1400)&s.condition.isin(['clean','cifar100n'])]
    if len(ci)!=18 or not ci.lower.le(ci.upper).all():raise ValueError('Incomplete interval report')
    for tag,ref in [('matched','ci_ref'),('now3','now3')]:
        avg=(measures.guard-measures[ref]).groupby([measures.bank,measures.condition]).mean()
        observed=ci[ci.reference.eq(tag)].set_index(KEY[:2]).reindex(avg.index)
        np.testing.assert_allclose(avg,observed.gain,atol=1e-6)
    return s,heads

def within_batch(q,mlp,view,b,c,curves,card):
    observed,net=checked_guard(q,mlp)
    data=observed[observed.condition.eq(c)]
    t=data[data.bank.eq(b)].sort_values('budget')
    head=net[net.condition.eq(c)&net.bank.eq(b)].sort_values('budget')
    hits=int(t.correct.iloc[0])
    refs=['now3','maxherding','uherding','fine_pc']
    with curves:
        ref=ui.reference(view,{m:TITLES[m] for m in refs},'pending')
        action='Leading class + pending images' if hits>50 else 'Immediate discount'
        st.caption(f'The first batch recovered {hits}/100 labels from their peers. The safeguard uses {action} '
                   'for the entire run. The 50% threshold was chosen after inspecting the first-batch diagnostic. '
                   'The number of classes affects this check.')
        def plot(frame,methods,metric,label,steps):
            points=frame.melt(id_vars='budget',value_vars=methods,var_name='method',value_name=metric)
            plots.draw(points,{m:TITLES[m] for m in methods},{label:metric},ref,'pending_'+metric,steps)
        if len(head):
            plot(head,refs+(['stop'] if head.stop.notna().all() else [])+['guard'],'cpu_mlp','MLP · 300 epochs',plots.HORIZON)
        methods=refs+['npc','stop']+(['published'] if t.published.notna().any() else [])
        plot(t,methods+(['pending'] if measured(c) else [])+['guard'],'one_nn','Cosine 1NN',cov.BUDGETS)
        st.caption('Identical selections give overlapping curves. The MLP tests the safeguard. Unit weight after 100 '
                   'has a separate MLP check on clean ImageNet50. The unconditional '
                   'class rule has 1NN scores on clean and human data. Synthetic runs test the safeguard only.')
    with card:
        st.subheader('Does using class votes within a batch help?',anchor=False)
        st.caption('Strict wins / 14 budgets (mean gain in points). Three refs uses the highest accuracy at each '
                   'budget across MaxHerding, U-Herding and fixed ProbCover. 1NN includes released U-Herding where verified. '
                   'Immediate uses the original discount. Unit after 100 removes that discount after the same first batch. '
                   'All comparisons start from the first-batch safeguard. Ties stay in the denominator.')
        rows=[]
        for bank,part in data[data.budget.le(1400)].groupby('bank'):
            h=net[net.bank.eq(bank)&net.condition.eq(c)]
            if len(part)!=14:raise ValueError('Missing guarded budget')
            row={'Dataset and features':study.NAMES[bank],'First batch':str(int(part.correct.iloc[0]))+'/100',
                 'Uses classes':'Yes' if part.correct.iloc[0]>50 else 'No',
                 '1NN · three refs':ui.record(part.guard-part.originals),
                 '1NN · immediate':ui.record(part.guard-part.now3),
                 '1NN · unit after 100':ui.record(part.guard-part.stop),
                 'MLP · three refs':ui.record(h.guard-h.originals) if len(h) else '—',
                 'MLP · immediate':ui.record(h.guard-h.now3) if len(h) else '—'}
            if measured(c):row['1NN · always use classes vs. three']=ui.record(part.pending-part.originals)
            if c=='clean':row['MLP · unit after 100 vs. three']=ui.record(h.stop-h.originals) if h.stop.notna().all() else '—'
            rows.append(row)
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        if measured(c):
            intervals=pd.read_csv(ROOT/'pending_ci.csv')
            rows=[]
            for bank,a in intervals[intervals.condition.eq(c)].groupby('bank'):
                row={'Dataset and features':study.NAMES[bank]}
                for tag,label in [('matched','vs. matched controls'),('now3','vs. immediate')]:
                    v=a.set_index('reference').loc[tag]
                    row[label]=f'{v.gain:+.2f} [{v.lower:+.2f}, {v.upper:+.2f}]'
                rows.append(row)
            st.subheader('How precise is the 1NN gain?',anchor=False)
            st.caption('Mean change [95% interval] in points. The matched controls include full-pool U-Herding, '
                       'MaxHerding, fixed ProbCover and ordinary coverage with the same three radii. '
                       'We resampled test images 5,000 times by class, keeping all 14 budgets for an image together. '
                       'This omits uncertainty from selecting a method or tuning radii.')
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
