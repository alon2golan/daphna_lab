"""Isolated changes to the same margin-based acquisition weight."""
import numpy as np
import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import consensus_panel as cm, evidence_panel as ev

KEY=ev.KEY
GROUPS={'scarce':['confidence','equal'],'class_pair':['pair','winner']}
ARMS=[m for group in GROUPS.values() for m in group]
RESOLVED=['resolved','switch']
ENDPOINT=['shared_unc','center_unc']
TEMPORAL=['two_round','mean_unc']
RANK=['rank_only','margin_rank']
PREDICTORS=['nearest_label','mean_label']
NAMES={**cm.NAMES,'confidence':'Confidence share','equal':'Equal share','pair':'Class pair',
       'winner':'Winner only','poisson':'Poisson share','resolved':'Confidence count','switch':'Confidence switch',
       'shared_unc':'Center and target','center_unc':'Center only','dimension':'Effective dimension',
       'two_round':'Two-round margin','mean_unc':'Mean uncertainty','rank_only':'Class rank',
       'margin_rank':'Margin times rank','nearest_label':'Rank · nearest label','mean_label':'Rank · class mean'}
for m,color,symbol in [('confidence','#0156C2','circle'),('equal','#C7016B','diamond'),
                       ('pair','#007F79','triangle-up'),('winner','#6736B7','square'),
                       ('poisson','#B64300','diamond'),('resolved','#105FD0','circle'),('switch','#BF1463','square'),
                       ('shared_unc','#005DC4','diamond'),('center_unc','#C6116F','circle'),('dimension','#007858','triangle-up'),
                       ('rank_only','#BF2264','diamond'),('margin_rank','#1452AB','circle'),
                       ('nearest_label','#6930A5','triangle-up'),('mean_label','#087B72','square'),
                       ('two_round','#1457BD','diamond'),('mean_unc','#C10B56','circle')]:
    ev.plots.STYLES[NAMES[m]]=(color,'solid',symbol)


def paired():
    q,_,h,_=cm.paired()
    # The historical vote panel also used 'winner' for an unrelated control.
    controls=KEY+['calibrated','originals','consensus','maxherding','uherding','published','fine_pc','pc65','now3']
    q=q[controls+['npc','with_npc']]
    h=h[controls]
    parent=pd.read_csv(ev.ROOT/'consensus_trials.csv').query("method=='calibrated'")
    for prefix,arms in {**GROUPS,'resolved':RESOLVED,'endpoint':ENDPOINT,'temporal':TEMPORAL,'class_rank':RANK}.items():
        trial=pd.read_csv(ev.ROOT/f'{prefix}_trials.csv')
        net=pd.read_csv(ev.ROOT/f'{prefix}_mlp.csv')
        ev.verify(trial,300,'one_nn')
        ev.verify(net,140,'cpu_mlp')
        if set(trial.method)!={'calibrated',*arms} or set(net.method)!=set(arms):
            raise ValueError('Unexpected uncertainty selectors')
        t=trial.merge(parent,on=ev.PAIR,validate='one_to_one')
        common=200 if prefix=='temporal' else 100
        shared=trial[trial.budget.le(common)].groupby(KEY).membership_key.nunique()
        if len(t)!=100 or not shared.eq(1).all() or not trial.changed.between(0,(trial.budget-common).clip(lower=0)).all():
            raise ValueError('Expected the calibrated parent with identical first batches')
        np.testing.assert_allclose(t.one_nn_x,t.one_nn_y,atol=1e-6)
        x=net.merge(trial,on=ev.PAIR,validate='one_to_one')
        if len(x)!=140:
            raise ValueError('Different labeled sets between classifiers')
        np.testing.assert_allclose(x.one_nn_x,x.one_nn_y,atol=1e-6)
        q=q.merge(trial.pivot(index=KEY,columns='method',values='one_nn')[arms],on=KEY,validate='one_to_one')
        h=h.merge(net.pivot(index=KEY,columns='method',values='cpu_mlp')[arms],on=KEY,validate='one_to_one')
        for g,n in [(q,100),(h,70)]:
            if len(g)!=n or g[arms].isna().any().any():
                raise ValueError('Missing matched budgets')
            first=g[g.budget.le(common)]
            for m in arms:
                np.testing.assert_allclose(first[m],first.calibrated,atol=1e-6)
    ranked=pd.read_csv(ev.ROOT/'class_rank_trials.csv')
    cheap=pd.read_csv(ev.ROOT/'rank_source_trials.csv')
    ev.verify(cheap,300,'one_nn')
    common=cheap.merge(ranked,on=ev.PAIR,validate='one_to_one')
    if (len(common)!=100 or set(cheap.method)!={'rank_only',*PREDICTORS}
            or not cheap.changed.between(0,cheap.budget-100).all()
            or not cheap[cheap.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()):
        raise ValueError('Unmatched Class rank controls')
    np.testing.assert_allclose(common.one_nn_x,common.one_nn_y,atol=1e-6)
    q=q.merge(cheap.pivot(index=KEY,columns='method',values='one_nn')[PREDICTORS],on=KEY,validate='one_to_one')
    if len(q)!=100 or q[PREDICTORS].isna().any().any():raise ValueError('Incomplete predicted classes')
    # Keep the strongest earlier 1NN method visible under both classifiers.
    old=pd.read_csv(ev.ROOT/'cover_chance_trials.csv').query("kernel=='shared' and method=='poisson'")
    mlp=pd.read_csv(ev.ROOT/'cover_chance_mlp.csv')
    if len(old.merge(mlp,on=ev.PAIR,validate='one_to_one'))!=70:
        raise ValueError('Inconsistent Poisson share orders')
    q=q.merge(old[KEY+['one_nn']].rename(columns={'one_nn':'poisson'}),on=KEY,validate='one_to_one')
    h=h.merge(mlp[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'poisson'}),on=KEY,validate='one_to_one')
    if len(q)!=100 or len(h)!=70:
        raise ValueError('Missing Poisson share controls')
    dim=pd.read_csv(ev.ROOT/'mass_shrink_trials.csv').query("method=='dimension'")
    fits=pd.read_csv(ev.ROOT/'mass_shrink_mlp.csv')
    linked=dim.merge(fits,on=ev.PAIR,validate='one_to_one')
    if len(linked)!=70:raise ValueError('Missing matched Effective dimension controls')
    np.testing.assert_allclose(linked.one_nn_x,linked.one_nn_y,atol=1e-6)
    q=q.merge(dim[KEY+['one_nn']].rename(columns={'one_nn':'dimension'}),on=KEY,validate='one_to_one')
    h=h.merge(fits[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'dimension'}),on=KEY,validate='one_to_one')
    if len(q)!=100 or len(h)!=70:raise ValueError('Missing Effective dimension controls')
    return q,h


def score(q,h,c,methods=ARMS):
    rows=[]
    for b in ev.FOCUS:
        for title,frame in [('1NN',q),('MLP',h)]:
            g=frame[frame.condition.eq(c)&frame.bank.eq(b)&frame.budget.le(1400)]
            if not len(g):continue
            for m in ev.available(g,methods):
                row={'Dataset and features':ev.study.NAMES[b],'Classifier':title,'Weight':NAMES[m]}
                for k,label in [('calibrated','Calibrated margin'),('originals','Best of three'),('now3','Immediate discount'),
                                ('consensus','Consensus margin'),('poisson','Poisson share'),
                                ('maxherding','MaxHerding'),('published','Published U'),
                                ('uherding','Full-pool U'),('fine_pc','Fixed ProbCover'),
                                ('with_npc','Also include NPC')]:
                    row[label]=ev.ui.record(g[m]-g[k]) if ev.available(g,[k]) else '—'
                if m in ENDPOINT+TEMPORAL+RANK+PREDICTORS:
                    row[NAMES['dimension']]=ev.ui.record(g[m]-g.dimension)
                if m in RANK+PREDICTORS:
                    row['vs. Class rank']=ev.ui.record(g[m]-g.rank_only) if m!='rank_only' else '—'
                if m=='two_round':
                    row['vs. Mean uncertainty']=ev.ui.record(g[m]-g.mean_unc)
                elif m=='mean_unc':row['vs. Mean uncertainty']='—'
                rows.append(row)
    return pd.DataFrame(rows)


REFS=['maxherding','uherding','published','pc','fine_pc']
NOISY=['confidence','pair','winner','shared_unc','two_round','rank_only']


def noise_data():
    def stack(suffix):
        return pd.concat([pd.read_csv(ev.ROOT/f'noisy_{study}_{suffix}.csv')
                          for study in ['share','pair','endpoint','temporal','class_rank']],ignore_index=True)
    d=stack('trials')
    net=stack('mlp')
    arc=pd.read_csv(ev.ROOT/'noisy_share_audit.csv')
    total=len(REFS)+len(NOISY)+1
    ev.verify(d,112*total,'one_nn')
    ev.verify(net,24*total,'cpu_mlp')
    if set(d.method)!={*REFS,'calibrated',*NOISY} or set(net.method)!=set(d.method):
        raise ValueError('Missing noise controls')
    initial=d[d.budget.le(200)&d.method.isin(['calibrated','two_round'])].groupby(KEY)
    if len(initial)!=16 or not initial.size().eq(2).all() or not initial.membership_key.nunique().eq(1).all():
        raise ValueError('Two-round margin must replay the first 200 selections')
    joint=net.merge(d,on=ev.PAIR,validate='one_to_one')
    if len(joint)!=24*total or set(joint.budget)!={400,800,1400}:
        raise ValueError('MLP and 1NN orders differ')
    np.testing.assert_allclose(joint.one_nn_x,joint.one_nn_y,atol=1e-6)
    a=arc.merge(d,on=ev.PAIR,validate='one_to_one')
    mismatch=a.bank.eq('imagenet50')&a.condition.eq('sym50')&a.budget.ge(800)
    if len(a)!=112 or mismatch.sum()!=7 or not a.membership_key.ne(a.membership_key_archive).equals(mismatch):
        raise ValueError('An unexpected U-Herding reference changed')
    np.testing.assert_allclose(a.loc[~mismatch,'one_nn_archive'],a.loc[~mismatch,'one_nn_y'],atol=1e-6)
    frames=[]
    for t,field,n in [(d,'one_nn',112),(net,'cpu_mlp',24)]:
        w=t.pivot(index=KEY,columns='method',values=field).reset_index()
        columns=REFS.copy()
        if field=='one_nn':
            w=w.merge(arc[KEY+['one_nn_archive']].rename(columns={'one_nn_archive':'archive'}),on=KEY,validate='one_to_one')
            columns.append('archive')
        if len(w)!=n or w.isna().any().any():
            raise ValueError('Incomplete noise grid')
        w['originals']=w[columns].max(axis=1)
        if field=='one_nn':
            npc=pd.read_csv(ev.ROOT/'noisy_endpoint_npc.csv')
            w=w.merge(npc,on=KEY,validate='one_to_one')
            if len(w)!=n or not w.npc.between(0,100).all():raise ValueError('Missing NPC comparison')
            w['with_npc']=w[['originals','npc']].max(axis=1)
        frames.append(w)
    return frames


def noise_page(view,b,c):
    q,h=noise_data()
    special=b=='imagenet50' and c=='sym50'
    names={**NAMES,'published':'U-Herding · released replay','archive':'U-Herding · original archive',
           'pc':ev.ui.pc_style(.85 if b=='imagenet50' else .65),'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
    ev.plots.STYLES[names['published']]=('#6417A7','solid','triangle-down')
    ev.plots.STYLES[names['archive']]=('#D33C16','solid','square')
    if b!='simclr':ev.plots.STYLES[names['pc']]=('#125B87','solid','diamond')
    bases=['calibrated','originals','maxherding','uherding','published','fine_pc']
    if b!='simclr':bases.append('pc')
    st.caption('All variants start with the same 100 images as Calibrated margin. '
               'Two-round margin also shares the next 100. '
               'Three MLP checkpoints and 14 cosine 1NN '
               'checkpoints per noise level, one fixed draw. The two SimCLR ProbCover histories coincide. '
               'NPC uses AUM-retained labels with 1NN only.')
    if special:
        st.info('At 800 labels and above, the released U-Herding replay selects different images from the '
                'archive. The 1NN plot includes both and uses the better one in Best of three. '
                'Only the replay has matched CPU MLP measurements at 800 and 1,400.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        ref=ev.ui.reference(view,{k:names[k] for k in bases},'scarce_noise')
        for frame,field,title in [(h,'cpu_mlp','MLP · 300 epochs'),(q,'one_nn','Cosine 1NN')]:
            g=frame[frame.bank.eq(b)&frame.condition.eq(c)].sort_values('budget')
            extra=['archive'] if field=='one_nn' and special else []
            if field=='one_nn':extra.append('npc')
            ev.plot(g,{m:names[m] for m in [*NOISY,*bases,*extra]},field,title,ref,g.budget.tolist())
    with card:
        st.caption('Strict wins and mean gain in percentage points. MLP uses 400, 800 and 1,400 labels. '
                   '1NN uses every 100 labels through 1,400. ImageNet50 at 50% noise uses the released '
                   'replay for MLP and includes the archived U-Herding results for 1NN.')
        rows=[]
        summary=[]
        for field,frame in [('1NN',q),('MLP',h)]:
            screen=frame[frame.condition.isin(['sym20','sym50'])]
            for m in NOISY:
                summary.append({'Classifier':field,'Weight':NAMES[m],
                    'vs. Calibrated margin':ev.ui.record(screen[m]-screen.calibrated),
                    'vs. MaxHerding':ev.ui.record(screen[m]-screen.maxherding),
                    'vs. Best U-Herding':ev.ui.record(screen[m]-screen.filter(
                        items=['published','uherding','archive']).max(axis=1)),
                    'vs. Best ProbCover':ev.ui.record(screen[m]-screen[['pc','fine_pc']].max(axis=1)),
                    'vs. Best of three':ev.ui.record(screen[m]-screen.originals),
                    'Also include NPC':ev.ui.record(screen[m]-screen.with_npc) if field=='1NN' else '—'})
            for (bank,case),g in screen.groupby(KEY[:2]):
                for m in NOISY:
                    rows.append({'Dataset and features':ev.study.NAMES[bank],'Noise':ev.cov.ui.condition_name(case),
                        'Classifier':field,'Weight':NAMES[m],'vs. Calibrated margin':ev.ui.record(g[m]-g.calibrated),
                        'vs. Best of three':ev.ui.record(g[m]-g.originals),
                        'Also include NPC':ev.ui.record(g[m]-g.with_npc) if field=='1NN' else '—',
                        'vs. MaxHerding':ev.ui.record(g[m]-g.maxherding),
                        'vs. Full-pool U':ev.ui.record(g[m]-g.uherding),
                        'vs. Released replay':ev.ui.record(g[m]-g.published),
                        'vs. Best ProbCover':ev.ui.record(g[m]-g[['pc','fine_pc']].max(axis=1))})
        st.markdown('**All three banks at 20% and 50% symmetric noise**')
        st.caption('Each family uses its strongest measured version at each budget. '
                   'Best of three requires beating all three families at that same budget.')
        st.dataframe(pd.DataFrame(summary),hide_index=True,width='stretch')
        st.markdown('**By dataset, features and noise level**')
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')


def flip_profile(c):
    profile=pd.read_csv(ev.ROOT/'temporal_profile.csv')
    t=profile[profile.method.eq('calibrated')&profile.condition.eq(c)]
    rows=[]
    for b,g in t.groupby('bank'):
        if sorted(g.budget)!=list(range(300,1401,100)) or not g.seed.eq(0).all():
            raise ValueError('Incomplete prediction history')
        flips=g.flip_chosen.sum()
        stable=100*len(g)-flips
        rows.append({'Dataset and features':ev.study.NAMES[b],'Changed predictions':f'{flips}/1,200',
                     'Error after change':f'{g.error_flip.sum()/flips:.1%}',
                     'Error after agreement':f'{(g.error-g.error_flip).sum()/stable:.1%}'})
    return pd.DataFrame(rows)


def page(view):
    left,right=st.columns([1.25,1])
    b=left.selectbox('Dataset and feature bank',ev.FOCUS,format_func=ev.study.NAMES.get,key='scarce_bank')
    cases=['clean','sym20','sym50']+([] if b=='imagenet50' else ['cifar100n'])
    c=right.selectbox('Noise condition',cases,format_func=ev.cov.ui.condition_name,key='scarce_case')
    if c in ('sym20','sym50'):
        noise_page(view,b,c)
        return
    q,h=paired()
    options={'Centers and classes':ARMS,'Confidence discount':RESOLVED,'Center vs. target':ENDPOINT,
             'Two consecutive rounds':TEMPORAL,'Class rank':RANK}
    subset=st.radio('Comparison',list(options),horizontal=True,key='scarce_group')
    methods=options[subset]
    if methods==RANK:
        st.caption('Class rank measures how far a target falls from the center of its predicted class compared '
                   'with the labeled examples of that class. Margin times rank multiplies that rank by uncertainty. '
                   'The nearest-label and class-mean variants change only how the class is predicted during selection.')
    elif methods==TEMPORAL:
        st.caption('Keep the last two predictions for each image. Mean uncertainty averages their uncertainties. '
                   'Two-round margin adds the smaller probability gap when the predicted class changes. '
                   'The first 200 selections match Calibrated margin exactly.')
    elif methods==ENDPOINT:
        st.caption('Calibrated margin uses the uncertainty of the images represented by a candidate. '
                   'Center only uses the uncertainty of the candidate itself. Center and target uses their '
                   'geometric mean. All three choose the same first 100 images and train on all observed labels.')
    elif methods==RESOLVED:
        st.caption('Both rules discount a target only when the model is confident. '
                   'Confidence count scales the amount of support. Confidence switch averages two weights. '
                   'The first 100 images are identical to Calibrated margin and Immediate discount.')
    else:
        st.caption('Four changes to Calibrated margin. Confidence share and Equal share reduce the weight '
                   'of images that many centers can cover. Class pair and Winner only change which nearby '
                   'selections count as redundant. All four start with the same 100 images.')
    curves,card=st.tabs(['Learning curves','Scorecard'])
    with curves:
        names={**NAMES,'fine_pc':ev.ui.pc_style(ev.study.FINE[b])}
        bases=['calibrated','originals','consensus','poisson','maxherding','uherding','published','fine_pc']
        if methods in (RESOLVED,ENDPOINT,TEMPORAL,RANK):bases.insert(2,'now3')
        if methods in (ENDPOINT,TEMPORAL,RANK):bases.insert(2,'dimension')
        if methods==TEMPORAL:bases.insert(2,'mean_unc')
        if methods==RANK:
            bases=['calibrated','rank_only','originals','now3','dimension','maxherding','uherding','published','fine_pc']
        if b=='byol':bases.append('pc65')
        ref=ev.ui.reference(view,{m:names[m] for m in bases},'scarce')
        for frame,field,title in [(h,'cpu_mlp','MLP · 300 epochs'),(q,'one_nn','Cosine 1NN')]:
            g=frame[frame.bank.eq(b)&frame.condition.eq(c)].sort_values('budget')
            if ref:g=g[g[ref].notna()]
            extra=['npc'] if field=='one_nn' else []
            if methods==RANK:extra=ev.available(g,PREDICTORS)+extra
            ev.plot(g,{m:names[m] for m in [*methods,*bases,*extra]},field,title,ref,g.budget.tolist())
        st.caption('Best of three takes the highest accuracy per budget across MaxHerding, both U-Herding '
                   'implementations and the fixed ProbCover controls. Published U ends at 1,400 on SimCLR '
                   'and ImageNet50. NPC uses AUM-retained labels with 1NN.')
    with card:
        st.caption('Strict wins out of 14 budgets and mean change in percentage points. '
                   '100–1,400 labels, one seed. Ties count as zero wins. A dash means no matched result.')
        show=methods+PREDICTORS if methods==RANK else methods
        st.dataframe(score(q,h,c,show),hide_index=True,width='stretch')
        st.caption('Both wins counts budgets where the same method beats the best of three with both classifiers. '
                   'A bank passes for a classifier with at least 12 wins out of 14 and a mean gain of '
                   'at least 0.50 percentage points. This table uses only banks with the chosen label condition.')
        st.dataframe(joint(q,h,c),hide_index=True,width='stretch')
        if methods==RANK:
            st.subheader('Class rank · cosine 1NN')
            st.caption('Each of 2,000 resamples keeps every budget of each test image together and preserves '
                       'the number of images per class. We choose the strongest of the three reference families '
                       'again for each budget in each resample. The intervals omit variation from training, '
                       'pool choice and method selection.')
            st.dataframe(rank_intervals(q,c),hide_index=True,width='stretch')
            st.subheader('Which images did we label?')
            st.caption('Averages from 400 to 1,400 labels. Neighbor agreement compares each selected image with '
                       'its nearest other selected image. Effective classes decreases when the labels are less balanced. '
                       'These observations alone cannot establish why accuracy changed.')
            st.dataframe(rank_diagnostic(q,h,c),hide_index=True,width='stretch')
        if methods==TEMPORAL:
            st.subheader('Did changes in prediction flag mistakes?')
            st.caption('Calibrated margin selections in the 12 batches ending at 300–1,400. Compare each current '
                       'prediction with the label received after the choice. For CIFAR-100N these are human labels. '
                       'These rates describe the selected training images only.')
            st.dataframe(flip_profile(c),hide_index=True,width='stretch')


def rank_intervals(q,c):
    src=pd.read_csv(ev.ROOT/'class_rank_intervals.csv')
    if len(src)!=15 or not src.draws.eq(2000).all():raise ValueError('Missing Class rank resamples')
    records=[]
    for rec in src[src.condition.eq(c)&src.reference.ne('originals')].itertuples():
        r='originals' if rec.reference=='reselected' else 'calibrated'
        a=q[q.bank.eq(rec.bank)&q.condition.eq(c)&q.budget.le(1400)]
        delta=(a.rank_only-a[r]).round(6)
        if len(a)!=14 or rec.wins!=delta.gt(0).sum() or abs(rec.gain-delta.mean())>1e-6:
            raise ValueError('Mismatched Class rank intervals')
        records.append({'Dataset and features':ev.study.NAMES[rec.bank],'Reference':NAMES[r],
                        'Wins and gain (pp)':ev.ui.record(delta),'95% interval (pp)':f'{rec.lower:+.2f} to {rec.upper:+.2f}',
                        'Validation wins':f'{rec.valid_wins}/14','Validation gain (pp)':round(rec.valid_gain,3)})
    return pd.DataFrame(records)


def rank_diagnostic(q,h,c):
    d=pd.read_csv(ev.ROOT/'class_rank_composition.csv')
    if len(d)!=700 or not d.seed.eq(0).all() or d.duplicated(KEY+['method']).any():
        raise ValueError('Invalid labeled-set diagnostics')
    t=d[d.condition.eq(c)&d.budget.between(400,1400)]
    rows=[]
    for bank in ev.FOCUS:
        present=t[t.bank.eq(bank)]
        if present.empty:continue
        for m in ['now3','published','calibrated',*RANK]:
            g=present[present.method.eq(m)].sort_values('budget')
            for table,metric in [(q,'one_nn'),(h,'cpu_mlp')]:
                current=table[table.bank.eq(bank)&table.condition.eq(c)&table.budget.between(400,1400)]
                if len(current)!=11:raise ValueError('Missing composition pairs')
                np.testing.assert_allclose(g[metric],current.sort_values('budget')[m],atol=1e-6)
            rows.append({'Dataset and features':ev.study.NAMES[bank],'Method':NAMES[m],
                         'Effective classes':round(g.effective_classes.mean(),2),
                         'Neighbor agreement':f'{g.purity.mean():.1%}',
                         'Mean same-class cosine':round(g.mean_same.mean(),3),
                         'Feature effective rank':round(g['rank'].mean(),1),
                         '1NN (%)':round(g.one_nn.mean(),2),'MLP (%)':round(g.cpu_mlp.mean(),2)})
    return pd.DataFrame(rows)


def passing(delta):
    banks=delta.groupby(level='bank')
    if not banks.size().eq(14).all():raise ValueError('Expected 14 matched budgets per feature bank')
    ok=(delta.gt(0).groupby(level='bank').sum()>=12)&(banks.mean()>=.5)
    return f'{ok.sum()}/{len(ok)}'


def joint(q,h,c):
    a=q[q.condition.eq(c)&q.budget.le(1400)].set_index(KEY).sort_index()
    b=h[h.condition.eq(c)].set_index(KEY).sort_index()
    if not a.index.equals(b.index):raise ValueError('Missing matched 1NN or MLP measurement')
    rows=[]
    for m in [*ARMS,*RESOLVED,*ENDPOINT,*TEMPORAL,*RANK,'calibrated','consensus','poisson','now3','dimension']:
        d1=(a[m]-a.originals).round(6)
        d2=(b[m]-b.originals).round(6)
        rows.append({'Weight':NAMES[m],'Both wins':int((d1.gt(0)&d2.gt(0)).sum()),'Pairs':len(a),
                     '1NN':ev.ui.record(d1),'MLP':ev.ui.record(d2),
                     '1NN banks passed':passing(d1),'MLP banks passed':passing(d2)})
    return pd.DataFrame(rows).sort_values('Both wins',ascending=False,kind='stable')
