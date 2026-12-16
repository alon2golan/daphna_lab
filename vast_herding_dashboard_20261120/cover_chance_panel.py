"""Keep ball reliability and support-count ablations separate from the main CovHerding plots."""
import pandas as pd
import numpy as np
import streamlit as st
from vast_herding_dashboard_20261120 import consensus_panel as cm, evidence_panel as ev

KEY=ev.KEY
PARENTS={'shared':'positive','mh':'maxherding','pc':'fine_pc'}
KERNELS={'shared':'Shared votes','mh':'MaxHerding','pc':'ProbCover'}
COUNT=['positive','poisson','threshold','independent']
REPAIR=['quality','miss','repair']
PARTS=['positive','poisson','variance','squared']
NAMES={**cm.NAMES,'variance':'Overlap variance','squared':'Squared support',
       'unit':'Shared votes · unit','poisson':'Poisson share','threshold':'Common threshold','independent':'Independent matches',
       'miss':'Nearest mismatch','quality':'Ball agreement','repair':'Ball agreement × mismatch'}
for m,color,pattern in [('variance','#83229E','square'),('squared','#055BBB','triangle-up'),
                        ('unit','#AA1775','square'),('poisson','#B64300','diamond'),('threshold','#163E99','circle'),
                        ('independent','#9E005A','square'),('quality','#007C59','diamond'),
                        ('miss','#B64300','circle'),('repair','#1F53BD','square')]:
    ev.plots.STYLES[NAMES[m]]=(color,'solid',pattern)


def data():
    q,_=cm.prev.angular.paired()
    _,_,h,_=cm.paired()
    t=pd.read_csv(ev.ROOT/'cover_chance_trials.csv')
    d=pd.read_csv(ev.ROOT/'ball_repair_trials.csv')
    net=pd.read_csv(ev.ROOT/'cover_chance_mlp.csv')
    ev.verify(net,70,'cpu_mlp')
    if set(t.kernel)!=set(KERNELS) or set(d.kernel)!={'mh','pc'} or net.method.nunique()!=1:
        raise ValueError('The kernel comparison is incomplete')
    chosen=net.method.iloc[0]
    if chosen not in COUNT[1:]:
        raise ValueError('Expected a validation-selected weight')
    out={}
    for family,parent in PARENTS.items():
        g=t[t.kernel.eq(family)]
        ev.verify(g,2320,'one_nn')
        if family=='shared':
            audit=g.merge(net,on=ev.PAIR,validate='one_to_one')
            if len(audit)!=70:raise ValueError('MLP and 1NN orders differ')
            np.testing.assert_allclose(audit.one_nn_x,audit.one_nn_y,atol=1e-6)
            h=h.merge(net[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':chosen}),on=KEY,validate='one_to_one')
            if len(h)!=70:raise ValueError('Missing MLP budget')
            base=q.drop(columns='positive')
            check=q[KEY+['positive']].rename(columns={'positive':'baseline'})
        else:
            r=d[d.kernel.eq(family)]
            ev.verify(r,2320,'one_nn')
            g=pd.concat([g,r],ignore_index=True)
            if not g.changed.between(0,g.budget-100).all():raise ValueError('Invalid first batch')
            if not g[g.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all():
                raise ValueError('First 100 images must match')
            base=q.drop(columns="positive")
            check=base[KEY+[parent]].rename(columns={parent:'baseline'})
        if not g.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all():
            raise ValueError('Noise assignments changed across methods')
        frame=g.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        frame=frame.merge(check,on=KEY,validate='one_to_one')
        if len(frame)!=580 or frame.isna().any().any():raise ValueError('Missing paired 1NN checkpoints')
        np.testing.assert_allclose(frame.positive if family=='shared' else frame.unit,frame.baseline,atol=1e-6)
        out[family]=base.merge(frame.drop(columns=['unit','baseline'],errors='ignore'),on=KEY,validate='one_to_one')
    transfer=pd.read_csv(ev.ROOT/'chance_transfer_trials.csv')
    ev.verify(transfer,400,'one_nn')
    extra=q[~q.bank.isin(ev.FOCUS)].merge(transfer[KEY+['one_nn']].rename(columns={'one_nn':'poisson'}),
                                         on=KEY,validate='one_to_one')
    if len(extra)!=400:raise ValueError('Missing Barlow Twins or MoCo comparison')
    out['shared']=pd.concat([out['shared'],extra],ignore_index=True)
    h['unit']=h.mix_unit
    parts=pd.read_csv(ev.ROOT/'overlap_parts_trials.csv')
    fitted=pd.read_csv(ev.ROOT/'overlap_parts_mlp.csv')
    ev.verify(parts,2940,'one_nn')
    ev.verify(fitted,70,'cpu_mlp')
    linked=parts.merge(fitted,on=ev.PAIR,validate='one_to_one')
    if len(linked)!=70 or set(fitted.method)!={'variance'}:raise ValueError('Unpaired variance results')
    np.testing.assert_allclose(linked.one_nn_x,linked.one_nn_y,atol=1e-6)
    m=parts.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    all_rows=out['shared'].merge(m,on=KEY,validate='one_to_one')
    np.testing.assert_allclose(all_rows.positive_x,all_rows.positive_y,atol=1e-6)
    out['shared']=all_rows.drop(columns='positive_y').rename(columns={'positive_x':'positive'})
    h=h.merge(fitted[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'variance'}),on=KEY,validate='one_to_one')
    if len(all_rows)!=980 or len(h)!=70:raise ValueError('Missing overlap checkpoints')
    return out,h,chosen


def score(g,c,methods,parent,h=None):
    rows=[]
    for b in ev.study.NAMES:
        for title,frame in [('1NN',g),('MLP',h)]:
            if frame is None:continue
            u=frame[frame.bank.eq(b)&frame.condition.eq(c)&frame.budget.le(1400)]
            for m in ev.available(u,methods):
                row={'Dataset and features':ev.study.NAMES[b],'Head':title,'Weight':NAMES[m]}
                anchors=['unit'] if parent=='positive' else []
                for k in dict.fromkeys([parent,*anchors,'originals','positive','maxherding','uherding','published','fine_pc','with_npc','budget_oracle','extended']):
                    key={'with_npc':'Include NPC','budget_oracle':'All seven radii','extended':'Extended'}.get(k,NAMES.get(k))
                    row[key]=ev.ui.record(u[m]-u[k]) if k!=m and ev.available(u,[k]) else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def half_data():
    t=pd.read_csv(ev.ROOT/'half_pool_trials.csv')
    if (len(t)!=1820 or not t.pool_seed.eq(20261216).all()
        or not t.groupby(['bank','half']).eligible_sha.nunique().eq(1).all()
        or not t.groupby('bank').eligible_sha.nunique().eq(2).all()
        or not t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()):
        raise ValueError('Expected two disjoint acquisition pools per bank')
    g=[]
    for b,part in t.groupby('bank'):
        pcs=sorted(name for name in part.method.unique() if name.startswith('pc'))
        if len(pcs)!=7:raise ValueError('Missing radius control')
        for h,d in part.groupby('half'):
            ev.verify(d,182 if b=='imagenet50' else 364,'one_nn')
            for metric in ['one_nn','validation']:
                q=d.pivot(index=KEY,columns='method',values=metric).reset_index()
                if q.isna().any().any():raise ValueError('Missing budget')
                q['fixed']=q['pc'+str(round(1000*ev.study.FINE[b]))]
                q['best_pc']=q[pcs].max(axis=1)
                q['originals']=q[['maxherding','uherding','fixed']].max(axis=1)
                q['sweep']=q[['originals','best_pc']].max(axis=1)
                g.append(q.assign(half=h,metric=metric))
    return pd.concat(g,ignore_index=True)


def halves(view):
    t=half_data()
    left,mid,right=st.columns([1.25,1,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='chalf_bank')
    c=mid.selectbox('Noise condition',['clean'] if b=='imagenet50' else ['clean','cifar100n'],
                    format_func=ev.cov.ui.condition_name,key='chalf_case')
    h=right.selectbox('Acquisition pool',[0,1],format_func=['First half','Second half'].__getitem__,key='chalf_half')
    st.caption('The two eligible pools share no images. Each graph and every selection were rebuilt from zero. '
               'Both halves use the same test set. U-Herding uses the calibrated full-pool classifier. '
               'Published U-Herding and NPC were outside this replication.')
    names={**NAMES,'fixed':ev.ui.pc_style(ev.study.FINE[b]),'best_pc':'Best of seven ProbCover radii',
           'originals':'Three families · fixed radius','sweep':'Three families · all radii',
           'unit':'Shared votes · unit'}
    ev.plots.STYLES[names['originals']]=('#53616E','solid','star')
    ev.plots.STYLES[names['sweep']]=('#101820','solid','star')
    ev.plots.STYLES[names['best_pc']]=('#376BB4','solid','circle')
    refs=['originals','sweep','maxherding','uherding','fixed','positive','now3','unit']
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{m:names[m] for m in refs},'chalf')
        g=t[t.bank.eq(b)&t.condition.eq(c)&t.half.eq(h)&t.metric.eq('one_nn')].sort_values('budget')
        ev.plot(g,{m:names[m] for m in ['poisson',*refs]},'one_nn','Cosine 1NN',ref,g.budget.tolist())
    with card:
        rows=[]
        for (bank,i,metric),v in t[t.condition.eq(c)].groupby(['bank','half','metric']):
            row={'Dataset and features':ev.study.NAMES[bank],'Half':i+1,
                 'Split':'Test' if metric=='one_nn' else 'Training validation'}
            for r in refs:
                row['Fixed ProbCover' if r=='fixed' else names[r]]=ev.ui.record(v.poisson-v[r])
            rows.append(row)
        st.caption('Poisson share vs each column, strict wins and average gain in points at 100–1,400 '
                   'labels. All radii uses the best of seven ProbCover radii at each budget.')
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')


def page(view):
    split=st.radio('Training pool',['Original pools','Disjoint halves'],horizontal=True,key='cc_pool')
    if split=='Disjoint halves':
        halves(view)
        return
    frames,h,chosen=data()
    left,mid,right=st.columns([1.2,1,1])
    b=left.selectbox('Dataset and feature bank',list(ev.study.NAMES),format_func=ev.study.NAMES.get,key='cc_bank')
    c=mid.selectbox('Noise condition',ev.study.conditions(b),format_func=ev.cov.ui.condition_name,key='cc_case')
    k=right.selectbox('Acquisition method',list(KERNELS) if b in ev.FOCUS else ['shared'],format_func=KERNELS.get,key='cc_kernel')
    g=frames[k]
    p=PARENTS[k]
    methods=COUNT
    if k!='shared':
        group=st.radio('Weight comparison',['Count representatives','Ball agreement'],horizontal=True,key='cc_group')
        if group=='Ball agreement':methods=REPAIR
    else:
        group=st.radio('Weight comparison',['Count representatives','Overlap components'],horizontal=True,key='cc_parts')
        if group=='Overlap components':methods=PARTS
    if methods==PARTS:
        st.caption('Positive square adds the match strength p after each selection. '
                   'Does it help because of its certain component p² or the uncertain part p(1−p)? '
                   'Both components use the exact same coverage kernel. Only Overlap variance advanced to MLP.')
    elif methods==REPAIR:
        st.caption('Give each target more weight when the images in its ball agree, when its nearest labeled '
                   'image is a poor match, or when both hold. Only the target weight changes after the first 100.')
    else:
        st.caption('Compare how the same graph similarities reduce a target’s weight. '
                   'Each new choice counts immediately. MaxHerding and ProbCover keep their own first 100 images. '
                   'Shared votes starts from zero.')
    if b not in ev.FOCUS:
        st.caption('Barlow Twins and MoCo use Shared votes only. Their U-Herding control uses the full pool.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        v=g[g.bank.eq(b)&g.condition.eq(c)].sort_values('budget')
        n=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget') if k=='shared' else None
        keys=list(dict.fromkeys([p,'originals','maxherding','uherding','fine_pc']))
        if k=='shared':keys.append('unit')
        if v.published.notna().any():keys.append('published')
        if b=='byol':keys.append('pc65')
        ref=ev.ui.reference(view,{m:names[m] for m in keys},'cc_'+k)
        if n is not None and len(n):
            ev.plot(n,{m:names[m] for m in [chosen,*(['variance'] if methods==PARTS else []),*keys]},'cpu_mlp','MLP · 300 epochs',ref,n.budget.tolist())
        else:
            st.caption('The MLP follow-up covers Shared votes on clean and human labels only.')
        if ref:v=v[v[ref].notna()]
        lines=list(dict.fromkeys([*ev.available(v,methods),*keys,*ev.available(v,['npc'])]))
        ev.plot(v,{m:names[m] for m in lines},'one_nn','Cosine 1NN',ref,v.budget.tolist())
        st.caption('Best of three uses the strongest available MaxHerding, U-Herding or fixed ProbCover '
                   'control at each budget. NPC uses AUM-retained labels with 1NN.')
    with card:
        st.caption('Strict wins and average gain in accuracy points at 100–1,400 labels. '
                   'A dash means a self-comparison or no matched measurement. '
                   f'{NAMES[chosen]} advanced from training validation to the MLP under Shared votes.')
        st.dataframe(score(g,c,methods,p,h if k=='shared' else None),hide_index=True,width='stretch')

        st.caption('All seven radii gives ProbCover its best of seven radii at each budget in addition to the '
                   'three reference families. Extended adds the available NPC, Fermat, calibrated ProbCover '
                   'and TypiClust controls. All results use one acquisition seed.')
        if k=='shared' and c in ('clean','cifar100n'):
            t=pd.read_csv(ev.ROOT/'chance_intervals.csv')
            v=t[t.reference.eq('reselected')&t.condition.eq(c)]
            st.subheader('Poisson share · 1NN robustness')
            st.caption('Compare to the three reference families. Each of 2,000 class-stratified resamples '
                       'keeps all budgets for an image together and reselects the best reference per budget. '
                       'The range reflects test images only. The separate training validation split has been '
                       'used for model selection.')
            rows=[{'Dataset and features':ev.study.NAMES[r.bank], 'Test wins':f'{r.wins}/14',
                   'Test (pp)':round(r.gain,3),'95% resampled range (pp)':f'{r.lower:+.2f} to {r.upper:+.2f}',
                   'Validation wins':f'{r.valid_wins}/14','Validation (pp)':round(r.valid_gain,3)}
                   for r in v.itertuples()]
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
