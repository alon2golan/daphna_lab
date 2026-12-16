"""View matched support-normalization studies without changing the main CovHerding page."""
import numpy as np
import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import cover_chance_panel as cc, evidence_panel as ev

KEY=ev.KEY
ARMS={'balance':['source','balanced','projected'],'shrink':['dimension','narrow','broad']}
MEANS=['midpoint','geometric','harmonic']
REPEATS=['skip_owner','skip_largest','repeats']
BLENDS=['pair_corr','pair_gap']
VIEWS=['joint_cos','separate','local_cov','global_cov','graph_scale','both_scale']
SPLIT=['visual_residual','visual_prediction']
FERMAT={f'fermat{p}{s}':f'Fermat p={p} · '+('with self' if s else 'without self')
        for p in [2,3,5] for s in ('','_self')}
NAMES={**cc.NAMES,'source':'Equal source','density3':'Relative occupancy','balanced':'Balanced overlap',
       'projected':'Projected source','dimension':'Effective dimension','narrow':'Boost narrow',
       'broad':'Reduce broad','midpoint':'Fixed midpoint','sweep':'Best of three · seven radii',
       'geometric':'Geometric midpoint','harmonic':'Harmonic midpoint','unit3':'Shared votes · unit',
       'binary3':'Three balls · unit','balls':'Best ball coverage','fixed':'Fixed ProbCover',
       'skip_owner':'Exclude owner','skip_largest':'Exclude strongest','repeats':'Expected repeats',
       'instantf':'Fixed 50/50 mix','pair_corr':'Pair correlation','pair_gap':'Pair gap',
       'joint_cos':'Joint cosine','separate':'Separate discounts',
       'visual_residual':'Residual detail','visual_prediction':'Graph prediction',
       'local_cov':'Local covariance','global_cov':'Global covariance',
       'graph_scale':'Graph correction','both_scale':'Both corrections',
       'best_pc':'Best of seven ProbCover radii'}
for m,color,marker in [('dimension','#0758BD','diamond'),('source','#B31268','triangle-up'),
                       ('balanced','#1C8276','square'),('projected','#C26800','cross'),
                       ('midpoint','#8B4300','square'),('narrow','#008851','circle'),
                       ('broad','#862EA2','triangle-down'),('density3','#B86702','hexagon'),
                       ('skip_owner','#BC1362','circle'),('skip_largest','#008146','triangle-up'),
                       ('repeats','#C25D00','square'),('geometric','#BA1458','triangle-up'),('harmonic','#148940','triangle-down'),
                       ('pair_corr','#BC1362','circle'),('pair_gap','#007E60','triangle-up'),('instantf','#A94D00','square'),
                       ('joint_cos','#B31265','circle'),('separate','#007E60','triangle-up'),
                       ('visual_residual','#BC165F','diamond'),('visual_prediction','#007861','triangle-up'),
                       ('local_cov','#6234AC','diamond'),('global_cov','#D79A00','triangle-down'),
                       ('graph_scale','#007797','hexagon'),('both_scale','#D63528','cross'),
                       ('balls','#283C58','star'),('binary3','#B58100','hexagon'),('sweep','#172D55','star')]:
    ev.plots.STYLES[NAMES[m]]=(color,'solid',marker)


def read(file):
    return pd.read_csv(ev.ROOT/('mass_'+file+'.csv'))


def data():
    frames,net,_=cc.data()
    q=frames['shared']
    for tag,arms in ARMS.items():
        t=read(tag+'_trials')
        h=read(tag+'_mlp')
        ev.verify(t,4900,'one_nn')
        ev.verify(h,70,'cpu_mlp')
        check=h.merge(t,on=ev.PAIR,validate='one_to_one')
        if (len(check)!=70 or set(t.method)!={'density3','now3',*arms} or set(h.method)!={arms[0]}
                or not t.changed.between(0,t.budget-1).all()):
            raise ValueError('Unmatched support histories')
        np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
        a=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        g=q.merge(a,on=KEY,validate='one_to_one',suffixes=('','_repeat'))
        np.testing.assert_allclose(g.now3,g.now3_repeat,atol=1e-6)
        if tag=='shrink':
            np.testing.assert_allclose(g.density3,g.density3_repeat,atol=1e-6)
            g=g.drop(columns='density3_repeat')
        q=g.drop(columns='now3_repeat')
        net=net.merge(h[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':arms[0]}),on=KEY,validate='one_to_one')
        if len(q)!=980 or len(net)!=70 or q[arms].isna().any().any():
            raise ValueError('Incomplete support comparison')
    for t,rules in [(read('means_trials'),MEANS),(pd.read_csv(ev.ROOT/'redundancy_trials.csv'),REPEATS)]:
        ev.verify(t,4900,'one_nn')
        if set(t.method)!={'density3','now3',*rules}:
            raise ValueError('Unrecognized target correction')
        a=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        g=q.merge(a,on=KEY,validate='one_to_one',suffixes=('','_repeat'))
        for m in ['density3','now3']:
            np.testing.assert_allclose(g[m],g[m+'_repeat'],atol=1e-6)
        if len(g)!=980 or g[rules].isna().any().any():raise ValueError('Missing target comparisons')
        q=g.drop(columns=['density3_repeat','now3_repeat'])
    return q,net


def halves():
    d=read('half_trials')
    old=pd.read_csv(ev.ROOT/'half_pool_trials.csv')
    all_rows=pd.concat([d,old],ignore_index=True)
    keys=KEY+['half']
    if (len(d)!=420 or set(d.method)!={'dimension','source','midpoint'}
        or not all_rows.groupby(['bank','half']).eligible_sha.nunique().eq(1).all()
        or not all_rows.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
        or not all_rows.pool_seed.eq(20261216).all() or not d.seed.eq(0).all()):
        raise ValueError('Half-pool assignments changed')
    q=cc.half_data()
    out=[]
    for field in ['one_nn','validation']:
        a=d.pivot(index=keys,columns='method',values=field).reset_index()
        g=q[q.metric.eq(field)].merge(a,on=keys,validate='one_to_one')
        if len(g)!=140 or g[['dimension','source','midpoint']].isna().any().any():
            raise ValueError('Missing disjoint-pool result')
        out.append(g)
    return pd.concat(out,ignore_index=True)


def halves_page(view):
    t=halves()
    left,mid,right=st.columns([1.25,1,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='mass_half_bank')
    c=mid.selectbox('Noise condition',['clean'] if b=='imagenet50' else ['clean','cifar100n'],
                    format_func=ev.cov.ui.condition_name,key='mass_half_case')
    h=right.selectbox('Acquisition pool',[0,1],format_func=['First half','Second half'].__getitem__,key='mass_half_idx')
    st.caption('Two disjoint training pools, each with a new graph, the same clean test set and full-pool '
               'U-Herding. These runs omit published U-Herding and NPC. Fixed midpoint always sets ρ = 0.5.')
    names={**NAMES,'fixed':ev.ui.pc_style(ev.study.FINE[b]),'originals':'Best of three · fixed radius'}
    ev.plots.STYLES[names['originals']]=('#394453','solid','star')
    refs=['originals','sweep','now3','midpoint','source','poisson','positive','unit','maxherding','uherding','fixed']
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'mass_half')
        g=t[t.bank.eq(b)&t.condition.eq(c)&t.half.eq(h)&t.metric.eq('one_nn')].sort_values('budget')
        ev.plot(g,{m:names[m] for m in ['dimension',*refs]},'one_nn','Cosine 1NN',ref,g.budget.tolist())
    with card:
        records=[]
        for (bank,i,metric),g in t[t.condition.eq(c)].groupby(['bank','half','metric']):
            for m in ['dimension','source','midpoint']:
                row={'Dataset and features':ev.study.NAMES[bank],'Half':i+1,'Weight':NAMES[m],
                     'Split':'Test' if metric=='one_nn' else 'Training validation'}
                for r in refs:
                    row[NAMES[r]]=ev.ui.record(g[m]-g[r]) if r!=m else '—'
                records.append(row)
        st.caption('Wins and mean gain in points at 100–1,400. Best of three uses the fixed radius. '
                   'Seven radii allows ProbCover its strongest radius at every budget.')
        st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch')


def scores(q,h,c,methods):
    rows=[]
    for b in ev.study.NAMES:
        for label,t in [('1NN',q),('MLP',h)]:
            g=t[t.bank.eq(b)&t.condition.eq(c)&t.budget.le(1400)]
            for m in ev.available(g,methods):
                row={'Dataset and features':ev.study.NAMES[b],'Classifier':label,'Weight':NAMES[m]}
                if methods in (VIEWS,SPLIT):
                    row[NAMES['instantf']]=ev.ui.record(g[m]-g.instantf)
                for r in ['originals','now3','dimension','source','unit','positive','poisson','maxherding','uherding','published',
                          'fine_pc','with_npc','budget_oracle','extended']:
                    key={'with_npc':'With NPC','budget_oracle':'Seven radii','extended':'Extended'}.get(r,NAMES.get(r))
                    row[key]=ev.ui.record(g[m]-g[r]) if m!=r and ev.available(g,[r]) else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def view_data(q,h,split=False):
    parent=None
    parts=[('view_average',VIEWS[:2]),('view_metric',VIEWS[2:4]),('view_volume',VIEWS[4:])]
    if split:parts.append(('view_split',SPLIT))
    for name,arms in parts:
        raw=pd.read_csv(ev.ROOT/(name+'_trials.csv'))
        ev.verify(raw,4900,'one_nn')
        controls=['instantf','now3','density3']
        if set(raw.method)!={*controls,*arms}:
            raise ValueError('Unexpected two-view acquisition')
        current=raw[raw.method.isin(controls)]
        if parent is not None and len(parent.merge(current,on=ev.PAIR,validate='one_to_one'))!=2940:
            raise ValueError('Two-view reference selections differ')
        parent=current
        wide=raw.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        joined=q.merge(wide,on=KEY,validate='one_to_one',suffixes=('','_repeat'))
        if len(joined)!=980 or joined[arms].isna().any().any():
            raise ValueError('Missing two-view scores')
        for m in controls:
            np.testing.assert_allclose(joined[m],joined[m+'_repeat'],atol=1.e-6)
        q=joined.drop(columns=[m+'_repeat' for m in controls])
    mlp=pd.read_csv(ev.ROOT/'view_volume_mlp.csv')
    ev.verify(mlp,140,'cpu_mlp')
    trial=pd.read_csv(ev.ROOT/'view_volume_trials.csv')
    match=mlp.merge(trial,on=ev.PAIR,validate='one_to_one')
    if len(match)!=140 or set(mlp.method)!=set(VIEWS[4:]):
        raise ValueError('Unmatched MLP selections for graph volume')
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1.e-6)
    h=h.merge(mlp.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index(),on=KEY,validate='one_to_one')
    if len(h)!=70 or h[VIEWS[4:]].isna().any().any():
        raise ValueError('Missing MLP pairs for two views')
    if split:
        neural=pd.read_csv(ev.ROOT/'view_split_mlp.csv')
        ev.verify(neural,70,'cpu_mlp')
        same=neural.merge(raw,on=ev.PAIR,validate='one_to_one')
        if len(same)!=70 or not same.method.eq('visual_prediction').all():
            raise ValueError('Feature split classifier used a different acquisition')
        np.testing.assert_allclose(same.one_nn_x,same.one_nn_y,atol=1.e-6)
        h=h.merge(neural[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'visual_prediction'}),
                  on=KEY,how='left',validate='one_to_one')
        if h.visual_prediction.isna().any():raise ValueError('Missing feature split MLP score')
    f=pd.read_csv(ev.ROOT/'fermat_grid.csv')
    q=q.merge(f[KEY+list(FERMAT)],on=KEY,validate='one_to_one')
    if len(q)!=980 or not q[list(FERMAT)].apply(lambda col:col.between(0,100)).all().all():
        raise ValueError('Unmatched Fermat references')
    q['fermat_best']=q[list(FERMAT)].max(axis=1)
    return q,h


def view_intervals(q,c,split=False):
    prefix='view_split' if split else 'view'
    t=pd.read_csv(ev.ROOT/f'{prefix}_intervals.csv')
    if split:t=t.assign(method='visual_prediction')
    family=pd.read_csv(ev.ROOT/f'{prefix}_family.csv')
    size=9 if split else 7
    if (len(t)!=(15 if split else 30) or not t.draws.eq(2000).all()
            or len(family)!=5*size or not family.draws.eq(2000).all()
            or not family['count'].eq(family.condition.map({'clean':3*size,'cifar100n':2*size})).all()):
        raise ValueError('Missing paired intervals for the feature comparison')
    rows=[]
    for r in t[t.condition.eq(c)&t.reference.ne('originals')].itertuples():
        ref='originals' if r.reference=='reselected' else r.reference
        g=q[q.bank.eq(r.bank)&q.condition.eq(c)&q.budget.le(1400)]
        delta=(g[r.method]-g[ref]).round(6)
        if len(delta)!=14 or delta.gt(0).sum()!=r.wins or abs(delta.mean()-r.gain)>1.e-6:
            raise ValueError('Intervals and matching scores differ')
        adjusted='—'
        if ref=='originals':
            u=family[family.method.eq(r.method)&family.bank.eq(r.bank)&family.condition.eq(c)]
            if len(u)!=1 or u.wins.item()!=r.wins or abs(u.gain.item()-r.gain)>1.e-6:
                raise ValueError('Simultaneous comparison mismatch')
            adjusted=f'{u.lower.item():+.2f} to {u.upper.item():+.2f}'
        rows.append({'Bank':ev.study.NAMES[r.bank],'Weight':NAMES[r.method],'Reference':NAMES[ref],
                     'Wins and gain (pp)':ev.ui.record(delta),'95% interval (pp)':f'{r.lower:+.2f} to {r.upper:+.2f}',
                     'Simultaneous 95% (pp)':adjusted,
                     'Validation wins':f'{r.valid_wins}/14','Validation gain (pp)':round(r.valid_gain,3)})
    return pd.DataFrame(rows)


def view_controls(q,c,split=False):
    names={**FERMAT,'typiclust':'TypiClust','pc_calibrated':'Calibrated ProbCover',
           'fermat_best':'Best Fermat per budget','extended':'Best across all families'}
    rows=[]
    for b in ev.FOCUS:
        g=q[q.bank.eq(b)&q.condition.eq(c)&q.budget.le(1400)]
        if not len(g):continue
        if len(g)!=14 or g[list(names)].isna().any().any():
            raise ValueError('Missing controls for two-view scores')
        best=g[['originals','npc','fermat_best','typiclust','pc_calibrated']].max(axis=1)
        np.testing.assert_allclose(best,g.extended,atol=1.e-6)
        for m in ['instantf',*(SPLIT if split else VIEWS[4:])]:
            row={'Bank':ev.study.NAMES[b],'Weight':NAMES[m]}
            row.update({names[r]:ev.ui.record(g[m]-g[r]) for r in names})
            rows.append(row)
    return pd.DataFrame(rows)


def intervals(c):
    t=read('intervals')
    r=t[t.condition.eq(c)&t.reference.eq('reselected')]
    rows=[{'Bank':ev.study.NAMES[x.bank],'Test wins':f'{x.wins}/14','Gain (pp)':round(x.gain,3),
           '95% range (pp)':f'{x.lower:+.2f} to {x.upper:+.2f}',
           'Validation wins':f'{x.valid_wins}/14','Validation gain (pp)':round(x.valid_gain,3)}
          for x in r.itertuples()]
    return pd.DataFrame(rows)


PARENTS={'pc':'fine_pc','mh':'maxherding'}
KERNELS={'pc':'ProbCover','mh':'MaxHerding'}


def transfers():
    frames,_,_=cc.data()
    reference=frames['shared']
    refs=['originals','maxherding','uherding','published','fine_pc','npc','with_npc','extended','budget_oracle']
    t=read('direct_trials')
    if set(t.kernel)!=set(PARENTS) or not t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all():
        raise ValueError('Direct comparisons must use the same annotation vector')
    out={}
    for k,parent in PARENTS.items():
        d=t[t.kernel.eq(k)]
        ev.verify(d,1740,'one_nn')
        if (set(d.method)!={'unit','now3','dimension'} or not d.changed.between(0,d.budget-100).all()
            or not d[d.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()):
            raise ValueError('Incorrect first batch or parent for direct transfer')
        a=d.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        g=a.merge(reference[KEY+refs],on=KEY,validate='one_to_one')
        if len(g)!=580 or g[['unit','now3','dimension',parent]].isna().any().any():
            raise ValueError('Missing direct kernel measurements')
        np.testing.assert_allclose(g.unit,g[parent],atol=1e-6)
        out[k]=g
    return out


def transfers_page(view):
    t=transfers()
    left,mid,right=st.columns([1.25,1,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='mass_direct_bank')
    c=mid.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='mass_direct_case')
    k=right.selectbox('Original kernel',list(KERNELS),format_func=KERNELS.get,key='mass_direct_kernel')
    st.caption(f'Only the target weight changes. The first 100 images and kernel come from {KERNELS[k]}. '
               'All selected images enter the support count. Both variants use cosine 1NN.')
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    refs=['originals','maxherding','fine_pc','uherding','published']
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in [PARENTS[k],*refs,'now3']},'mass_direct')
        g=t[k][t[k].bank.eq(b)&t[k].condition.eq(c)].sort_values('budget')
        if ref:g=g[g[ref].notna()]
        ev.plot(g,{m:names[m] for m in ['dimension','now3',*refs,*ev.available(g,['npc'])]},
                'one_nn','Cosine 1NN',ref,g.budget.tolist())
    with card:
        records=[]
        for family,frame in t.items():
            for bank,g in frame[frame.condition.eq(c)&frame.budget.le(1400)].groupby('bank'):
                for m in ['dimension','now3']:
                    row={'Dataset and features':ev.study.NAMES[bank],'Kernel':KERNELS[family],'Weight':NAMES[m],
                         'vs. original kernel':ev.ui.record(g[m]-g.unit)}
                    for r in ['now3',*refs]:
                        row[NAMES[r]]=ev.ui.record(g[m]-g[r]) if m!=r and ev.available(g,[r]) else '—'
                    records.append(row)
        st.caption('Strict wins and mean change in points at 100–1,400, including the common first batch. '
                   'Original kernel uses the corresponding selector with unit weights.')
        st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch')


def weight_transfer():
    """Keep the start, all score inputs and the classifier fixed within each kernel."""
    t=pd.read_csv(ev.ROOT/'split_transfer_trials.csv')
    early=pd.read_csv(ev.ROOT/'view_split_trials.csv')
    early=early[early.bank.isin(ev.FOCUS)&early.method.isin(['instantf','visual_prediction'])]
    keys=KEY+['seed','annotation_sha256']
    if (len(t)!=5220 or not t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
            or len(early.merge(t[keys].drop_duplicates(),on=keys,validate='many_to_one'))!=1160):
        raise ValueError('Mismatched annotations in the first-batch comparison')
    cold=early.pivot(index=KEY,columns='method',values='one_nn').add_prefix('early_').reset_index()
    q=cc.data()[0]['shared']
    refs=['maxherding','uherding','published','fine_pc','npc','originals','with_npc','unit','extended','budget_oracle']
    q=q[KEY+refs].rename(columns={'unit':'shared_unit'}).merge(cold,on=KEY,validate='one_to_one')
    out={}
    for k,p in {**PARENTS,'shared':'shared_unit'}.items():
        part=t[t.kernel.eq(k)]
        ev.verify(part,1740,'one_nn')
        if (set(part.method)!={'unit','instantf','visual_prediction'} or not part.changed.between(0,part.budget-100).all()
                or not part[part.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()):
            raise ValueError('The first 100 images must match')
        g=part.pivot(index=KEY,columns='method',values='one_nn').reset_index().merge(q,on=KEY,validate='one_to_one')
        if len(g)!=580:raise ValueError('Missing a matched weight measurement')
        np.testing.assert_allclose(g.unit,g[p],atol=1.e-6,rtol=0)
        out[k]=g
    return out


def weight_transfer_page(view):
    frames=weight_transfer()
    kernels={'shared':'Shared votes',**KERNELS}
    left,mid,right=st.columns([1.25,1,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='wt_bank')
    c=mid.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='wt_case')
    k=right.selectbox('Original kernel',list(kernels),format_func=kernels.get,key='wt_kernel')
    st.caption('All three variants start with the same 100 images from '+kernels[k]+'. '
               'Only the target weight changes from image 101. Cosine 1NN uses every labeled image.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    methods=['visual_prediction','instantf']
    with curves:
        g=frames[k]
        g=g[g.bank.eq(b)&g.condition.eq(c)].sort_values('budget')
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        parent=PARENTS.get(k,'unit')
        refs=list(dict.fromkeys([parent,'originals','maxherding','fine_pc','uherding','published',*ev.available(g,['npc'])]))
        ref=ev.ui.reference(view,{m:names[m] for m in refs+methods},'weight_transfer_'+k)
        if ref:g=g[g[ref].notna()]
        ev.plot(g,{m:names[m] for m in methods+refs},'one_nn','Cosine 1NN',ref,g.budget.tolist())
        st.caption('Best of three takes the highest accuracy at each budget across ProbCover, MaxHerding '
                   'and both U-Herding runs where available. Published U-Herding can end at 1,400.')
    with card:
        records=[]
        parts=[]
        for family,frame in frames.items():
            for bank,g in frame[frame.condition.eq(c)&frame.budget.le(1400)].groupby('bank'):
                for m in methods:
                    row={'Dataset and features':ev.study.NAMES[bank],'Kernel':kernels[family],'Weight':NAMES[m]}
                    for r,label in [('unit','vs. parent'),('originals','vs. best of three'),('with_npc','Include NPC'),
                                    ('maxherding','MaxHerding'),('uherding','U-Herding'),('published','Published U-Herding'),
                                    ('fine_pc','ProbCover')]:
                        row[label]=ev.ui.record(g[m]-g[r]) if ev.available(g,[r]) else '—'
                    records.append(row)
                    if family=='shared':
                        parts.append({'Dataset and features':ev.study.NAMES[bank],'Weight':NAMES[m],
                          'ProbCover vs. best':(g.fine_pc-g.originals).mean(),
                          'Switch to shared votes':(g.unit-g.fine_pc).mean(),
                          'Weight from 101':(g[m]-g.unit).mean(),
                          'Also weight first 100':(g['early_'+m]-g[m]).mean(),
                          'Total vs. best':(g['early_'+m]-g.originals).mean()})
        st.caption('Strict wins and average gain in percentage points at 100–1,400 labels. '
                   'The first budget always ties the unweighted parent.')
        st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch')
        st.markdown('**Where did the original shared-vote gain come from?**')
        st.caption('Read left to right. Each step changes one part of the previous run. The first four gains '
                   'add up to the full method’s gain over the best of three, before rounding. '
                   'Changing the first 100 choices can affect every later selection.')
        st.dataframe(pd.DataFrame(parts).round(3),hide_index=True,width='stretch')


def subset_data():
    t=read('subsets_curves')
    cols=['dimension',*MEANS,'now3','unit3','binary3','anchor_pc','fine_pc','balls']
    if (len(t)!=3430 or t.duplicated(KEY+['pool_seed']).any()
        or not t.groupby(KEY).pool_seed.nunique().eq(5).all()
        or set(t.pool_seed)!=set(range(101,106)) or not t[cols].apply(lambda v:v.between(0,100)).all().all()):
        raise ValueError('Missing training subsets')
    np.testing.assert_allclose(t.balls,t[['binary3','anchor_pc','fine_pc']].max(axis=1),atol=1.e-6)
    raw=pd.read_csv(ev.ROOT/'view_pools_trials.csv')
    keys=KEY+['pool_seed']
    if (len(raw)!=6090 or raw.duplicated(keys+['method']).any() or not raw.seed.eq(0).all()
        or not raw.one_nn.between(0,100).all() or set(raw.method)!={'instantf','both_scale','dimension'}
        or not raw.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Missing paired subset runs')
    wide=raw.pivot(index=keys,columns='method',values='one_nn').reset_index()
    t=t.merge(wide,on=keys,how='left',validate='one_to_one',suffixes=('','_again'))
    primary=t.bank.isin(ev.FOCUS)
    if not t[['instantf','both_scale']].notna().all(axis=1).eq(primary).all():
        raise ValueError('Missing two-view subset orders')
    np.testing.assert_allclose(t.loc[primary,'dimension'],t.loc[primary,'dimension_again'],atol=1.e-6)
    new=pd.read_csv(ev.ROOT/'view_split_pool_trials.csv')
    pairs=new.merge(raw,on=ev.PAIR+['pool_seed'],validate='one_to_one')
    if (len(new)!=4060 or len(pairs)!=2030 or not pairs.method.eq('instantf').all()
            or not new.one_nn.between(0,100).all() or not new.seed.eq(0).all()
            or not new.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Unmatched training pools for graph prediction')
    np.testing.assert_allclose(pairs.one_nn_x,pairs.one_nn_y,atol=1.e-6)
    sub=new[new.method.eq('visual_prediction')][keys+['one_nn']].rename(columns={'one_nn':'visual_prediction'})
    t=t.drop(columns='dimension_again').merge(sub,on=keys,how='left',validate='one_to_one')
    if not t.visual_prediction.notna().eq(t.bank.isin(ev.FOCUS)).all():
        raise ValueError('Missing training subsets for graph prediction')
    return t


def subset_page(view):
    t=subset_data()
    left,mid,right=st.columns([1.25,1,1])
    b=left.selectbox('Dataset and feature bank',list(ev.study.NAMES),format_func=ev.study.NAMES.get,key='mass_sub_bank')
    c=mid.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='mass_sub_case')
    seed=right.selectbox('Training subset',[0,*range(101,106)],format_func=lambda i:f'Seed {i}' if i else 'Mean of five',
                         key='mass_sub_seed')
    st.caption('Five overlapping 80% training pools per bank. Rebuild the graph and selection order inside each pool. '
               'The test images stay fixed. Best ball coverage takes the strongest of both fixed ProbCover controls '
               'and plain three-ball coverage at each budget in each pool. No MaxHerding or U-Herding runs here.')
    d=t[t.condition.eq(c)]
    g=d[d.bank.eq(b)]
    if seed:g=g[g.pool_seed.eq(seed)]
    g=g.groupby('budget',as_index=False).mean(numeric_only=True)
    refs=['balls','now3','dimension','unit3','binary3','fine_pc']
    if b in ev.FOCUS:refs.append('instantf')
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'mass_sub')
        keys=list(dict.fromkeys(['dimension',*MEANS,*ev.available(g,['both_scale','visual_prediction']),*refs]))
        ev.plot(g,{m:names[m] for m in keys},'one_nn','Cosine 1NN',ref,g.budget.tolist())
    with card:
        st.caption('Wins over 70 pool and budget pairs per bank, including all five subsets. '
                   'A pool win means a positive average across its 14 budgets.')
        rows=[]
        for bank,v in d.groupby('bank'):
            for m in ['dimension',*MEANS,*ev.available(v,['instantf','both_scale','visual_prediction'])]:
                gain=v[m]-v.balls
                pools=gain.groupby(v.pool_seed).mean().round(6).gt(0).sum()
                row={'Dataset and features':ev.study.NAMES[bank],'Weight':NAMES[m],'Pools above best ball coverage':f'{pools}/5'}
                for r in refs[:4]:
                    row[NAMES[r]]=ev.ui.record(v[m]-v[r]) if r!=m else '—'
                for r in ['instantf','dimension']:
                    if m in ('both_scale','visual_prediction'):
                        dpool=(v[m]-v[r]).groupby(v.pool_seed).mean().round(6)
                        row['Pools above '+NAMES[r]]=f'{dpool.gt(0).sum()}/5'
                        row[NAMES[r]]=ev.ui.record(v[m]-v[r])
                rows.append(row)
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')


def pair_data():
    q,_=data()
    raw=pd.read_csv(ev.ROOT/'pair_mix_trials.csv')
    pin=pd.read_csv(ev.ROOT/'pair_mix_lock.csv')
    ev.verify(raw,300,'one_nn')
    parent=pd.read_csv(ev.ROOT/'vote_online.csv')
    hit=raw.merge(parent,on=ev.PAIR,validate='one_to_one')
    check=raw.merge(pin,on=ev.PAIR,validate='one_to_one')
    if (len(hit)!=100 or len(check)!=190 or len(pin)!=190 or set(raw.method)!={'instantf',*BLENDS}
            or not pin.graph_fraction.between(0,1).all() or not raw.changed.between(0,raw.budget-100).all()
            or not raw[raw.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()):
        raise ValueError('Unmatched histories or missing similarity weights')
    np.testing.assert_allclose(hit.one_nn_x,hit.one_nn_y,atol=1.e-6)
    t=raw.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    base=q.drop(columns=['instantf'],errors='ignore')
    joined=base.merge(t,on=KEY,validate='one_to_one')
    if len(joined)!=100 or joined[BLENDS].isna().any().any():raise ValueError('Missing paired budgets')
    return joined,pin


def pair_page(view):
    t,pin=pair_data()
    left,right=st.columns([1.3,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='pair_mix_bank')
    cases=['clean']+([] if b=='imagenet50' else ['cifar100n'])
    c=right.selectbox('Noise condition',cases,format_func=ev.cov.ui.condition_name,key='pair_mix_case')
    st.caption('The fixed mix averages graph and feature overlaps. Pair gap and Pair correlation learn the graph '
               'share again after each 100 labels. Only this share changes. All three start with the same 100 images.')
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    refs=['instantf','originals','now3','dimension','maxherding','uherding','published','fine_pc']
    if b=='byol':refs.append('pc65')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'pair_mix')
        g=t[t.bank.eq(b)&t.condition.eq(c)].sort_values('budget')
        if ref:g=g[g[ref].notna()]
        lines=[*BLENDS,*refs,*ev.available(g,['npc'])]
        ev.plot(g,{m:names[m] for m in lines},'one_nn','Cosine 1NN',ref,g.budget.tolist())
        st.caption('Only 1NN was evaluated. Published U-Herding ends at 1,400 on SimCLR and ImageNet50. '
                   'Best of three takes the highest measured reference at each budget. NPC uses AUM-retained labels.')
    with card:
        rows=[]
        for bank,g in t[t.condition.eq(c)&t.budget.le(1400)].groupby('bank'):
            for m in BLENDS:
                d=pin[pin.bank.eq(bank)&pin.condition.eq(c)&pin.method.eq(m)&pin.budget.lt(1400)]
                row={'Dataset and features':ev.study.NAMES[bank],'Weight':names[m],
                     'Mean graph share':f'{d.graph_fraction.mean():.1%}'}
                for r in ['instantf','originals','now3','dimension','maxherding','uherding','published','fine_pc','with_npc']:
                    label={'fine_pc':'Fixed ProbCover','with_npc':'Also include NPC'}.get(r,names.get(r))
                    row[label]=ev.ui.record(g[m]-g[r])
                rows.append(row)
        st.caption('Strict wins and mean gain in percentage points over 100–1,400, including the first batch. '
                   'The average graph share covers the 13 learned values used after the first 100 images.')
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')


def page(view):
    shortcut=st.query_params.get('study')
    pools=['Original pools','Disjoint halves','Direct transfers','80% subsets','Learning the mix','Target priors','Replacement chances','Weight only']
    default={'weight-transfer':'Weight only','replacement-chances':'Replacement chances'}.get(shortcut,'Original pools')
    split=st.radio('Study',pools,index=pools.index(default),
                   horizontal=True,key='mass_pool')
    if split=='Weight only':
        weight_transfer_page(view)
        return
    if split=='Replacement chances':
        from vast_herding_dashboard_20261120 import chance_weight_panel
        chance_weight_panel.page(view)
        return
    if split=='Target priors':
        from vast_herding_dashboard_20261120 import peer_panel
        peer_panel.page(view)
        return
    if split=='Learning the mix':
        pair_page(view)
        return
    if split=='80% subsets':
        subset_page(view)
        return
    if split=='Direct transfers':
        transfers_page(view)
        return
    if split=='Disjoint halves':
        halves_page(view)
        return
    q,h=data()
    left,mid,right=st.columns([1.3,1,1.2])
    b=left.selectbox('Dataset and feature bank',list(ev.study.NAMES),format_func=ev.study.NAMES.get,key='mass_bank')
    c=mid.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='mass_case')
    groups=['Effective dimension','Equal source','Fixed means','Repeated support','Two views','Feature split']
    group=right.selectbox('Comparison',groups,index=groups.index('Feature split') if shortcut=='graph-prediction' else 0,
                          key='mass_mode')
    methods={'Effective dimension':ARMS['shrink'],'Equal source':ARMS['balance'],'Fixed means':MEANS,
             'Repeated support':REPEATS,'Two views':VIEWS,'Feature split':SPLIT}[group]
    if group=='Feature split':
        q,h=view_data(q,h,split=True)
        st.caption('Only the visual similarity in Fixed 50/50 mix changes. Graph prediction keeps the part '
                   'of the image features that the graph can predict. Residual detail keeps what remains. '
                   'The test classifier still receives the original images’ features.')
        if c=='clean':
            st.caption('At 100–1,400 labels on CIFAR-100 BYOL, SimCLR and ImageNet50 BYOL, Graph prediction '
                       'beats Best of three in 41/42 clean 1NN comparisons and 22/42 with MLP. Its gain over '
                       'Fixed 50/50 mix is +0.03 points with 1NN. The smaller training pools favor it in 7/15 cases.')
    elif group=='Two views':
        q,h=view_data(q,h)
        st.caption('All six methods change the target weight used for selection. Joint cosine and Separate '
                   'discounts move the averaging step. Local and Global covariance transform only the feature '
                   'cosine. Graph correction and Both corrections reduce the influence of broad neighborhoods. '
                   'The fixed 50/50 mix is the matched control. Evaluation uses the original features.')
    elif group=='Repeated support':
        st.caption('The best coverage already comes from one selected image. Exclude owner removes that image '
                   'from the support count. Exclude strongest removes the largest graph overlap instead. '
                   'Expected repeats removes the estimated probability of any match. Only the weight changes.')
    else:
        rho=read('shrink_lock').query("method=='dimension'").set_index('bank').loc[b,'rho']
        st.caption(f'Equal source gives every selected image the same total influence. Effective dimension '
                   f'uses {rho:.1%} of that correction on this bank. Immediate discount is the matched parent. '
                   'Every other part of selection and evaluation stays fixed.')
    names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    refs=['originals','now3','source','unit','positive','poisson','maxherding','uherding','published','fine_pc']
    if group in ('Fixed means','Repeated support'):refs.insert(1,'dimension')
    if group in ('Two views','Feature split'):
        refs=['instantf','originals','dimension','now3','maxherding','uherding','published','fine_pc']
        if group=='Feature split':
            refs[:2]=['originals','instantf']
    if b=='byol':refs.append('pc65')
    if b=='imagenet50':
        st.caption('The fixed ProbCover references include 0.825 and 0.850. The shared kernel uses three radii.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        base=q[q.bank.eq(b)&q.condition.eq(c)].sort_values('budget')
        refs=[m for m in refs if m in base and base[m].notna().any()]
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'mass')
        hd=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget')
        if group=='Feature split':
            if len(hd):
                keys=['visual_prediction',*ev.available(hd,refs)]
                ev.plot(hd,{m:names[m] for m in keys},'cpu_mlp','MLP · 300 epochs',ref,hd.budget.tolist())
                st.caption('Graph prediction advanced to the MLP check after validation. Both heads evaluate the same images.')
            else:
                st.caption('Only 1NN was evaluated in this setting. The same images are selected for every label vector.')
            st.caption('See Pseudocode → Feature split. To inspect smaller training pools choose 80% subsets.')
        elif group=='Two views':
            if len(hd):
                keys=[*VIEWS[4:],*ev.available(hd,refs)]
                ev.plot(hd,{m:names[m] for m in keys},'cpu_mlp','MLP · 300 epochs',ref,hd.budget.tolist())
                st.caption('Graph correction won the validation comparison. Both corrections was added after '
                           'seeing its 1NN result. Both classifiers evaluate the same selections.')
            else:
                st.caption('Only 1NN was measured in this setting. All methods use training features alone to select images.')
        elif group=='Fixed means':
            st.caption('These three rules replace the adaptive correction with a fixed mean. Only cosine 1NN was evaluated.')
        elif group=='Repeated support':
            st.caption('All selections use training features alone. The same images are evaluated with each label vector.')
        elif len(hd):
            keys=list(dict.fromkeys(['dimension','source',*refs]))
            ev.plot(hd,{m:names[m] for m in keys},'cpu_mlp','MLP · 300 epochs',ref,hd.budget.tolist())
            st.caption('The validation winner of each stage advanced to the MLP. Both appear in this upper chart.')
        else:
            st.caption('The MLP follow-up covers the three primary banks on clean and human labels.')
        if ref:base=base[base[ref].notna()]
        extra=['density3'] if group=='Equal source' else []
        keys=list(dict.fromkeys([*methods,*extra,*refs,*ev.available(base,['npc'])]))
        ev.plot(base,{m:names[m] for m in keys},'one_nn','Cosine 1NN',ref,base.budget.tolist())
        st.caption('Best of three uses MaxHerding, both U-Herding versions and the fixed ProbCover controls '
                   'where measured. Published U is unavailable on Barlow Twins and MoCo. NPC uses AUM-retained labels.')
    with card:
        st.caption('Strict wins and mean change in points at 100–1,400 labels. Seven radii adds the strongest '
                   'of seven ProbCover radii at every budget. A dash means no comparison.')
        st.dataframe(scores(q,h,c,methods),hide_index=True,width='stretch')
        if group in ('Two views','Feature split'):
            st.subheader('Wider comparison · 1NN')
            st.caption('Each Fermat ProbCover column keeps a single power and self-coverage rule. The last '
                       'two columns choose a winner again at every budget. All families includes Best of three, '
                       'NPC, TypiClust, calibrated ProbCover and all six Fermat variants. These comparisons cover '
                       'CIFAR-100 BYOL and SimCLR and ImageNet50 BYOL where available.')
            st.dataframe(view_controls(q,c,split=group=='Feature split'),hide_index=True,width='stretch')
        if c in ('clean','cifar100n') and group=='Feature split':
            st.subheader('Graph prediction · 1NN')
            st.caption('2,000 paired test-image resamples preserve class counts and all budgets for each image. '
                       'Best of three is selected again in every draw. Simultaneous intervals cover all nine '
                       'two-view rules and the primary banks for this condition. They exclude earlier searches '
                       'and training pool variation. The fixed mix is the direct parent.')
            st.dataframe(view_intervals(q,c,split=True),hide_index=True,width='stretch')
        if c in ('clean','cifar100n') and group=='Two views':
            st.subheader('Graph corrections · 1NN')
            st.caption('The 2,000 paired resamples keep all budgets of each test image together and choose Best of '
                       'three again at each budget. Simultaneous intervals cover the seven two-view rules across '
                       'the primary banks for the chosen condition. They exclude earlier searches and training variation. '
                       'Open 80% subsets to check the comparison with the fixed mix on smaller training pools.')
            st.dataframe(view_intervals(q,c),hide_index=True,width='stretch')
        if c in ('clean','cifar100n') and group=='Effective dimension':
            st.subheader('Effective dimension · 1NN')
            st.caption('The 2,000 resamples each keep all budgets of each image together, preserve class counts '
                       'and reselect the best reference per budget. They measure test-image variation only. '
                       'The training validation images informed method selection.')
            st.dataframe(intervals(c),hide_index=True,width='stretch')
