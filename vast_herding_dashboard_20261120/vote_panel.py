"""Matched follow-ups to feature votes. Accessible only from the ablation page."""
import numpy as np
import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import evidence_panel as ev

KEY = ev.KEY
TITLES = {**ev.TITLES, 'originals': 'Best of three at each budget',
          'instantf': 'Immediate average overlap', 'pc65': 'ProbCover · 0.650', 'onlyf': 'Feature overlap', 'meanf': 'Average overlap',
          'jointf': 'Joint overlap', 'conflict': 'Nearest disagreement', 'localvote': 'Local covariance', 'globalvote': 'Global covariance',
          'classmean': 'Class means', 'shrinkmean': 'Smoothed class means', 'winner': 'Leading class discount',
          'keepnn': 'Nearest agreement', 'keepvote': 'Vote agreement', 'keepnear': 'Local agreement'}
GROUPS = {'Shortlist': ['conflict', 'keepnn'],
          'Label-free overlap': ['onlyf', 'jointf', 'meanf'],
          'Immediate timing': ['instantf'],
          'Vote distances': ['conflict', 'localvote', 'globalvote'],
          'Class counts': ['classmean', 'shrinkmean', 'winner'],
          'Reliability': ['keepnn', 'keepvote', 'keepnear']}
DETAIL = {
    'Immediate timing': 'Compare Immediate average overlap with Immediate discount to isolate the similarity change. '
                        'Compare with Average overlap to isolate when the count updates. Only the first selection must match.',
    'Label-free overlap': 'The direct control is Batch discount. Only the similarity used to discount repeated '
                          'directions changes. The selected images are identical across noise settings for each rule.',
    'Shortlist': 'Disagreement gives a target full uncertainty when its nearest label and vote winner differ. '
                 'Agreement estimates how much to trust all votes from the labeled set.',
    'Vote distances': 'Only the votes change. Local and global covariance adjust feature distances. '
                      'Disagreement keeps the distances and overrides uncertainty when the two predictions differ.',
    'Class counts': 'Class means divide each vote by its class count. Smoothing adds the average count to the divisor. '
                    'The last rule discounts targets whose winning class already has many labels.',
    'Reliability': 'Hide each labeled image from its own prediction and count correct predictions. '
                   'A higher agreement rate gives less weight to confident targets.'}
for k, color, point in [
    ('instantf', '#00805E', 'diamond'), ('onlyf', '#00805E', 'diamond'), ('meanf', '#155FC0', 'square'), ('jointf', '#B30B65', 'triangle-up'),
    ('pc65', '#7F461C', 'triangle-down'), ('originals', '#14202E', 'star'), ('conflict', '#00805E', 'diamond'),
    ('localvote', '#B30B65', 'triangle-up'), ('globalvote', '#155FC0', 'square'),
    ('classmean', '#00805E', 'diamond'), ('shrinkmean', '#155FC0', 'square'),
    ('winner', '#B30B65', 'triangle-up'), ('keepnn', '#155FC0', 'square'),
    ('keepvote', '#00805E', 'diamond'), ('keepnear', '#B30B65', 'triangle-up')]:
    ev.plots.STYLES[TITLES[k]] = (color, 'solid', point)


def read(name):
    return pd.read_csv(ev.ROOT/('vote_'+name+'.csv'))


def paired(q, heads):
    t, mlp = read('trials'), read('mlp')
    ev.verify(t, 3600, 'one_nn')
    ev.verify(mlp, 210, 'cpu_mlp')
    if not t.vs_parent.between(0, t.budget-100).all():
        raise ValueError('Invalid changes relative to the matched parent')
    parent = pd.concat([ev.read('blend_trials'), ev.read('noisy_trials')]).query('method=="times"')
    scalar = pd.read_csv(ev.ROOT/'cv_trials.csv').query('method=="scalar"')
    free = t.method.isin(GROUPS['Label-free overlap'])
    pair = pd.concat([df.merge(base, on=KEY+['seed','annotation_sha256'], validate='many_to_one')
                      for df,base in [(t[free], scalar),(t[~free],parent)]], ignore_index=True)
    first = pair[pair.budget.eq(100)]
    if (len(pair) != len(t) or len(first) != 180 or not first.membership_key_x.eq(first.membership_key_y).all()
            or not t.groupby(KEY[:2]+['method']).size().eq(20).all()):
        raise ValueError('Missing or unmatched vote histories')
    np.testing.assert_allclose(first.one_nn_x, first.one_nn_y, atol=1e-6)
    scored = mlp.merge(t, on=ev.PAIR, validate='one_to_one')
    if len(scored) != 210 or set(mlp.method) != {*GROUPS['Shortlist'], 'onlyf'}:
        raise ValueError('Missing paired MLP histories')
    np.testing.assert_allclose(scored.one_nn_x, scored.one_nn_y, atol=1e-6)
    radius = read('pc65')
    ev.verify(radius, 200, 'one_nn')
    if not radius.cpu_mlp.notna().eq(radius.condition.isin(['clean','cifar100n']) & radius.budget.le(1400)).all():
        raise ValueError('Incomplete BYOL radius check')
    if len(radius.merge(scalar, on=KEY+['annotation_sha256','seed'], validate='one_to_one')) != 200:
        raise ValueError('BYOL radius annotations differ')
    def combine(frame, data, metric):
        out = frame.merge(data.pivot(index=KEY, columns='method', values=metric).reset_index(),
                          on=KEY, validate='one_to_one')
        hist = radius.dropna(subset=[metric])[KEY+[metric]].rename(columns={metric:'pc65'})
        out = out.merge(hist, on=KEY, how='left', validate='one_to_one')
        if not out.pc65.notna().eq(out.bank.eq('byol')).all():
            raise ValueError('Missing original radius')
        if metric == 'one_nn' and (out.pc65 > out.originals+1e-6).any():
            raise ValueError('Strongest comparison omitted original radius')
        out['originals'] = out[['originals','pc65']].max(axis=1)
        if out[[*GROUPS['Shortlist'],'onlyf']].isna().any().any():
            raise ValueError('Missing shortlisted results')
        return out
    data, neural = combine(q, t, 'one_nn'), combine(heads, mlp, 'cpu_mlp')
    if len(data) != 580 or len(neural) != 70:
        raise ValueError('Incomplete follow-up grid')
    online = read('online')
    ev.verify(online, 580, 'one_nn')
    shared = online.merge(scalar, on=KEY+['seed','annotation_sha256'], validate='one_to_one')
    if (len(shared) != 580 or set(online.method) != {'instantf'}
            or not online.vs_parent.between(0, online.budget-1).all()):
        raise ValueError('Immediate timing comparison failed')
    data = data.merge(online[KEY+['one_nn']].rename(columns={'one_nn':'instantf'}),on=KEY,validate='one_to_one')
    if len(data) != 580:
        raise ValueError('Missing online curves')
    transfer = read('other')
    ev.verify(transfer, 400, 'one_nn')
    check = transfer.merge(scalar, on=KEY+['annotation_sha256','seed'], validate='one_to_one')
    if (len(check) != 400 or set(transfer.bank) != {'barlow', 'moco'}
            or not transfer.vs_parent.between(0, transfer.budget-1).all()):
        raise ValueError('Incomplete label-free transfer')
    others = q[~q.bank.isin(ev.FOCUS)].merge(transfer[KEY+['one_nn']].rename(columns={'one_nn':'instantf'}),
                                           on=KEY, validate='one_to_one')
    if len(others) != 400:
        raise ValueError('Missing reference for additional encoder')
    data = pd.concat([data, others], ignore_index=True)
    extra = read('online_mlp')
    ev.verify(extra, 70, 'cpu_mlp')
    fit = extra.merge(online, on=ev.PAIR, validate='one_to_one')
    if len(fit) != 70:
        raise ValueError('Unmatched immediate MLP memberships')
    np.testing.assert_allclose(fit.one_nn_x, fit.one_nn_y, atol=1e-6)
    neural = neural.merge(extra[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'instantf'}),
                          on=KEY,validate='one_to_one')
    if len(neural) != 70:
        raise ValueError('Missing immediate MLP curves')
    return data, neural, pd.concat([t, online, transfer], ignore_index=True)


def scoreboard(data, heads, c, arms):
    rows = []
    for bank, part in data[data.condition.eq(c)].groupby('bank'):
        for name, frame in [('1NN', part[part.budget.le(1400)]),
                            ('MLP', heads[heads.bank.eq(bank)&heads.condition.eq(c)])]:
            for m in ev.available(frame, arms):
                row = {'Dataset and features': ev.study.NAMES[bank], 'Head': name, 'Weight': TITLES[m]}
                base = 'scalar' if m in GROUPS['Label-free overlap'] else 'times'
                if m == 'instantf':
                    base = 'now3'
                    row['vs. batch average'] = ev.ui.record(frame[m]-frame.meanf) if ev.available(frame,['meanf']) else '—'
                for r, label in [(base,'vs. direct control'), ('originals','vs. best of three'),
                                 ('maxherding','MaxHerding'), ('uherding','U-Herding'), ('fine_pc','Fixed ProbCover'), ('pc65','BYOL PC 0.65'),
                                 ('now3','Immediate'), ('with_npc','Add NPC'), ('extended','Extended')]:
                    row[label] = ev.ui.record(frame[m]-frame[r]) if r in frame and frame[r].notna().all() else '—'
                rows.append(row)
    return pd.DataFrame(rows)


def rates(data):
    rows = []
    for bank, g in data[data.budget.le(1400)&data.bank.isin(ev.FOCUS)].groupby('bank'):
        for kind in ('sym', 'asym'):
            t = g[g.condition.str.startswith(kind)]
            for m in GROUPS['Shortlist']:
                row = {'Dataset and features': ev.study.NAMES[bank], 'Weight': TITLES[m],
                       'Noise': 'Symmetric' if kind == 'sym' else 'Asymmetric'}
                for rate in (20, 30, 40, 50):
                    u = t[t.condition.eq(kind+str(rate))]
                    row[f'{rate}%'] = ev.ui.record(u[m]-u.originals)
                row['All four'] = ev.ui.record(t[m]-t.originals)
                row['vs. previous weight'] = ev.ui.record(t[m]-t.times)
                rows.append(row)
    return pd.DataFrame(rows)


def page(q, heads, b, c, view):
    data, neural, t = paired(q, heads)
    clean_or_human = c in ('clean','cifar100n')
    options = list(GROUPS) if clean_or_human else ['Shortlist','Label-free overlap','Immediate timing']
    if b not in ev.FOCUS:
        options = ['Immediate timing']
    group = st.selectbox('Follow-up', options, key='ev_follow')
    overlap = group == 'Label-free overlap'
    base = 'scalar' if overlap else 'times'
    immediate = group == 'Immediate timing'
    if immediate:
        base = 'now3'
    arms = GROUPS[group]
    curves, card = st.tabs(['Learning curves', 'Scorecard'])
    with curves:
        common = [base, 'originals', 'maxherding', 'uherding', 'fine_pc', 'now3']
        if immediate:
            common[-1] = 'scalar'
        if b == 'byol':
            common.append('pc65')
        names = {**TITLES,'fine_pc':f'ProbCover · {ev.study.FINE[b]:.3f}'}
        ev.plots.STYLES[names['fine_pc']] = ev.plots.STYLES[TITLES['fine_pc']]
        ref = ev.ui.reference(view, {m:names[m] for m in common}, 'vote_follow_'+group)
        if b in ev.FOCUS:
            st.caption(DETAIL[group])
        else:
            st.caption('Transfer check on another feature bank. Only Immediate average overlap and the existing '
                       'controls were measured here. The immediate graph discount is the direct control.')
        if not immediate:
            st.caption(f'Each variant changes the target weight of {TITLES[base]} '
                   'after the same first 100 images. The evaluation classifier stays fixed within each chart.')
        h = neural[neural.bank.eq(b)&neural.condition.eq(c)].sort_values('budget')
        fitted = ev.available(h, arms)
        if fitted:
            ev.plot(h, {m:names[m] for m in common+fitted}, 'cpu_mlp',
                    'MLP · 300 epochs', ref, sorted(h.budget.unique().tolist()))
            if len(fitted) < len(arms):
                st.caption('Only the shortlisted variant in this group has an MLP run.')
        else:
            st.caption('This comparison has 1NN measurements only.')
        g = data[data.bank.eq(b)&data.condition.eq(c)].sort_values('budget')
        extra = ev.available(g, ['npc']) + (['published'] if g.published.notna().any() else [])
        if immediate and b in ev.FOCUS:
            extra.append('meanf')
        ev.plot(g, {m:names[m] for m in common+extra+arms}, 'one_nn', 'Cosine 1NN', ref, ev.cov.BUDGETS)
        st.caption(f'The fixed ProbCover sweep selected radius {ev.study.FINE[b]:.3f}. The best-of-three line also checks '
                   'the earlier ProbCover radii and released U-Herding wherever available. NPC uses AUM filtering and 1NN.')
    with card:
        st.subheader('Paired accuracy changes', anchor=False)
        st.caption('Strict wins / 14 budgets and average change in accuracy points from 100 to 1,400 labels. '
                   'Ties and losses count in the average. Best of three takes the strongest MaxHerding, U-Herding '
                   'or ProbCover measurement at each budget. Extended adds NPC and other measured coverage methods. '
                   'A dash means the comparison was unavailable.')
        st.dataframe(scoreboard(data, neural, c, arms), hide_index=True, width='stretch')
        if group == 'Shortlist':
            st.subheader('Synthetic noise · 1NN vs. best of three', anchor=False)
            st.caption('One paired noise realization. Each rate covers 14 budgets. Human annotations appear separately in the noise selector.')
            st.dataframe(rates(data), hide_index=True, width='stretch')
        if b in ev.FOCUS and clean_or_human and group != 'Class counts':
            intervals(c, arms)
        if b in ev.FOCUS and (overlap or immediate or b == 'byol'):
            repeated(b, overlap or immediate)
        if clean_or_human and not immediate:
            v = read('validation')
            ev.verify(v, 980, 'one_nn')
            s = v[v.bank.eq(b)&v.condition.eq(c)]
            rows = []
            for m in arms:
                r = {'Weight': TITLES[m]}
                for field,label in [('one_nn','1NN'), ('linear','Linear ridge'), ('prototype','Cosine class means')]:
                    p = s.pivot(index='budget', columns='method', values=field)
                    r[label] = ev.ui.record(p[m]-p[base])
                rows.append(r)
            st.subheader('Held-out training images vs. direct control', anchor=False)
            st.caption('The shortlist used the lowest clean bank average across 1NN and ridge. These images never entered selection.')
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
            if group == 'Vote distances':
                d = read('diagnostic')
                d = d[d.bank.eq(b)&d.condition.eq(c)]
                diag = d.groupby('method')[['vote_acc','one_nn','error_auc']].mean().reset_index()
                diag['method'] = diag.method.map(TITLES)
                st.subheader('Can the uncertainty rank 1NN mistakes?', anchor=False)
                st.caption('Identical labeled sets at 400, 800 and 1,400. AUC measures how often uncertainty ranks '
                           'an error above a correct prediction. Chance gives 0.5. Better ranking may still lead to worse selections.')
                st.dataframe(diag.rename(columns={'method':'Weight','vote_acc':'Class vote accuracy (%)',
                    'one_nn':'1NN accuracy (%)','error_auc':'Error AUC'}).round(3), hide_index=True, width='stretch')
        st.subheader('Images changed vs. direct control', anchor=False)
        subset = t[t.bank.eq(b)&t.condition.eq(c)&t.method.isin(arms)]
        counts = subset.pivot(index='budget', columns='method', values='vs_parent')[arms]
        st.dataframe(counts.rename(columns=TITLES).rename_axis('Label budget'), width='stretch')


def repeated(bank, show_methods):
    frame = read('repeat')
    t = frame[frame.bank.eq(bank)&frame.condition.str.startswith('sym')]
    if show_methods:
        st.subheader('Symmetric noise · 200 paired draws', anchor=False)
        st.caption('1NN only. At each budget the reference is the strongest expected fixed selector among MaxHerding '
                   'and the measured fixed ProbCover radii. U-Herding depends on observed labels and is excluded here. '
                   'Each cell shows the exact expected gain in points and how often the mean gain was positive over 14 budgets.')
        rows = []
        for m in ['scalar','now3','instantf',*GROUPS['Label-free overlap']]:
            z = t[t.method.eq(m)&t.reference.eq('fixed')].set_index('condition')
            row = {'Method': TITLES[m]}
            for rate in (20,30,40,50):
                v = z.loc['sym'+str(rate)]
                row[f'{rate}%'] = f'{v.expected:+.2f} · {int(v.positive)}/{int(v.reps)}'
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    if bank == 'byol':
        st.subheader('BYOL · ProbCover 0.65 minus 0.60', anchor=False)
        st.caption('1NN mean gain over 100–1,400 labels. The main plots use the original draw. '
                   'The range covers the central 95% of the 200 paired draws.')
        rows = []
        for v in t[t.method.eq('probcover')&t.reference.eq('fine_pc')].sort_values('condition').itertuples():
            rows.append({'Symmetric noise': v.condition[-2:]+'%', 'Original (pp)': f'{v.observed:+.2f}',
                         'Mean over 200 (pp)': f'{v.mean:+.2f}', 'Expected (pp)': f'{v.expected:+.2f}',
                         'Draw range (pp)': f'[{v.lower:+.2f}, {v.upper:+.2f}]'})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def intervals(c, arms):
    data = read('intervals')
    available = data[data.condition.eq(c)&data.method.isin(arms)]
    if not len(available):
        return
    rows = []
    for (bank, method), t in available.groupby(['bank','method']):
        row = {'Dataset and features': ev.study.NAMES[bank], 'Weight': TITLES[method]}
        for r in t.itertuples():
            key = 'Fixed references' if r.reference == 'best3' else TITLES[r.reference]
            row[key] = f'{r.mean_pp:+.2f} [{r.lower:+.2f}, {r.upper:+.2f}]'
        rows.append(row)
    st.subheader('1NN · mean gain and 95% interval', anchor=False)
    st.caption('Each test image keeps all 14 budgets across 5,000 class-stratified resamples. Fixed references use '
               'MaxHerding, full-pool classifier U-Herding and fixed ProbCover. The main scorecard also checks '
               'released U-Herding. These intervals condition on the chosen variants, references and training seed.')
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
