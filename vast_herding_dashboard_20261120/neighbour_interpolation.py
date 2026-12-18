"""Paired early-budget analysis for the four frozen Local and Global ablations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

FILE = Path(__file__).with_suffix('.npz')
BLEND = 'blend13_g0.4_b30'
OLD = {'clean': BLEND, 'symmetric': 'reg100', 'human': BLEND}
ANCHORS = {
    'local13': 'Local · original', 'global': 'Global · original',
    'reg13': 'Regularized Local 13', 'reg50': 'Local 50', 'reg100': 'Local 100',
    'global04': 'Global · α=0.4', 'blend13_g0.4_b15': 'Blend 13 · β=15',
    BLEND: 'Blend 13 · β=30', 'blend13_g0.4_b60': 'Blend 13 · β=60',
    'blend13_g0.4_b120': 'Blend 13 · β=120',
}
SAMPLES = {'mean': 'Mean of three runs', 'main': 'Main study', 'repeats': 'Mean of two repeats',
           'one': 'Repeat 1', 'two': 'Repeat 2'}
DRAW = {'mean': [0,1,2], 'main': [0], 'repeats': [1,2], 'one': [1], 'two': [2]}
FAMILY = {'A': 'Blend weights', 'B': 'Local settings', 'C': 'Global exponent', 'D': 'Class covariance'}


@st.cache_data(show_spinner=False)
def load(stamp):
    with np.load(FILE, allow_pickle=False) as f:
        return json.loads(f['config'].item()), f['scores']


def group(case):
    return 'symmetric' if case.startswith('sym') else case


def select(config, scores, bank='all', case='clean', method='all', run='mean'):
    banks = [i for i, b in enumerate(config['banks']) if bank in ('all', b)
             and (case != 'human' or b != 'imagenet50')]
    if not banks:
        raise ValueError('No human labels for ImageNet50')
    conditions = [1,2,3,4] if case == 'sym' else [config['cases'].index('cifar100n' if case=='human' else case)]
    methods = {'all':[0,1,2], 'random':[0], 'max':[1], 'pc':[2], 'active':[1,2]}[method]
    block = scores[DRAW[run]].mean(0)
    for axis, take in enumerate([banks, methods, conditions], 1):
        block = np.take(block, take, axis=axis)
    out = {}
    for key, values in zip(config['keys'], block):
        if group(case) == 'symmetric' and config['settings'].get(key, {}).get('family') == 'D':
            continue
        if not np.isfinite(values).all():
            raise ValueError(f'Incomplete paired data for {key}')
        out[key] = values.reshape(-1, len(config['budgets']))
    return out


def name(config, key):
    if key in ANCHORS:
        return ANCHORS[key]
    p = config['settings'][key]
    f, k = p['family'], p['k']
    if f == 'B':
        return f"B · Local {k} · λ={p['lam']:g} · α={p['alpha']:g}"
    if f == 'D':
        base = f"Blend {k} · β={p['beta']}" if 'beta' in p else f'Local {k}'
        return f"D · {base} · {p['side']} · ρ={p['rho']:g}"
    return f"{f} · Blend {k} · β={p['beta']} · αG={p['g']:g}"


def parent(config, key):
    """Change just the class adjustment or Global exponent, wherever that control exists."""
    p = config['settings'].get(key, {})
    if p.get('family') in ('C','D'):
        return f"blend{p['k']}_g0.4_b{p['beta']}" if 'beta' in p else f"reg{p['k']}"
    if p.get('family') == 'B' and p['lam'] == .75 and p['alpha'] == 1.25:
        return 'reg13'
    return None


def picks(config, case):
    choices = config['choices']
    regimes = ['clean','symmetric'] if case == 'human' else [group(case)]
    return list(dict.fromkeys([choices[f][r] for r in regimes for f in FAMILY if r in choices[f]]
                              + [choices['all']['joint']]))


def table(config, data, ref, keys):
    rows = []
    for k in keys:
        gap = (data[k] - data[ref]).round(8)
        control = parent(config, k)
        rows.append({'Method': name(config, k), 'Accuracy (%)': data[k].mean(), 'Gain (pp)': gap.mean(),
                     'Wins': f'{(gap>0).sum()}/{gap.size}' if k != ref else '—',
                     'Ties': int((gap==0).sum()) if k != ref else None,
                     'Budgets won': f'{(gap.mean(0).round(8)>0).sum()}/{gap.shape[1]}' if k != ref else '—',
                     'Matched control': name(config, control) if control else '',
                     'vs. control (pp)': (data[k]-data[control]).mean() if control else np.nan,
                     'ID': k})
    return pd.DataFrame(rows).set_index('ID').round(5)


def components(config, data):
    """Pair each intervention with its corresponding setting before averaging."""
    changes = {}
    for key, p in config['settings'].items():
        if key not in data:
            continue
        family = p['family']
        if family == 'A':
            # Same Local side, with and without a contribution from Global.
            target = 'A · Add Global to Local'
            ref = 'reg' + str(p['k'])
        elif family == 'B':
            if p['k'] == 25:
                continue
            target = f"B · Increase neighbours from 25 to {p['k']}"
            ref = key.replace('local'+str(p['k']), 'local25')
        elif family == 'C':
            target = 'C · Lower the Global exponent'
            ref = parent(config, key)
        else:
            target = 'D · Add class covariance'
            ref = parent(config, key)
        changes.setdefault(target, []).append((data[key]-data[ref]).mean())
    return pd.DataFrame([{'Change': k, 'Settings improved': f'{sum(x>1e-8 for x in v)}/{len(v)}',
                          'Mean gain (pp)': round(float(np.mean(v)), 4)}
                         for k,v in changes.items()])


def export():
    config, scores = load(FILE.stat().st_mtime_ns)
    frames = []
    for case in ('clean','sym','sym20','sym30','sym40','sym50','human'):
        ref = OLD[group(case)]
        for run in ('mean','main','one','two'):
            data = select(config, scores, case=case, run=run)
            frame = table(config, data, ref, data)
            settings = config['settings']
            frame['Family'] = [settings.get(k, {}).get('family','Prior') for k in frame.index]
            frame['Chosen on validation'] = frame.index.isin(picks(config, case))
            frame['Labels'], frame['Run'], frame['Reference'] = case, run, name(config, ref)
            for i,b in enumerate(config['banks'][:2 if case=='human' else 3]):
                frame[b+' gain (pp)'] = [np.split(data[k]-data[ref], 2 if case=='human' else 3)[i].mean()
                                         for k in frame.index]
            frames.append(frame)
    return pd.concat(frames)

def page(banks, cases, methods, curve):
    config, scores = load(FILE.stat().st_mtime_ns)
    choices = config['choices']['all']
    def label(k):
        return name(config, k)
    st.subheader('A–D · 100–2,000 labels', anchor=False)
    st.caption('174 settings on the same labeled images. Validation selected one setting per family '
               'before the three test runs. Filters keep those choices fixed.')
    a,b,c,d = st.columns([1.4,1.3,1.15,1.2])
    bank = a.selectbox('Dataset and features', list(banks), format_func=banks.get, key='ad_bank')
    case = b.selectbox('Labels', [k for k in cases if k!='human' or bank!='imagenet50'],
                       format_func=cases.get, key='ad_case')
    method = c.selectbox('Selection', list(methods), format_func=methods.get, key='ad_method')
    run = d.selectbox('Run', list(SAMPLES), format_func=SAMPLES.get, key='ad_run')
    data = select(config, scores, bank, case, method, run)
    regime = group(case)
    best = choices.get(regime, choices['joint'])
    selected = picks(config, case)
    baseline = OLD[regime]
    shortlist = list(dict.fromkeys([*selected, baseline, 'reg13', BLEND, 'blend13_g0.4_b60']))
    if regime == 'symmetric':
        st.caption('B won symmetric validation across 20–50%. D was evaluated only on clean and human labels. '
                   'The previous low-budget choice was Local 100.')
    elif regime == 'clean':
        st.caption('D won clean validation. The previous low-budget choice, Blend 13 with β=30, is also the A choice.')
    else:
        st.caption('CIFAR-100N uses the same human labels in every run. We show the clean and noisy choices '
                   'without selecting a winner on human labels. The reference is the previous fixed blend.')
    left, right = st.columns([1,1.8])
    mode = left.segmented_control('Display', ['Accuracy','Gain','Scoreboard'], default='Gain',
                                  key='ad_mode') or 'Gain'
    order = list(dict.fromkeys([baseline, *shortlist, *ANCHORS, *data]))
    ref = right.selectbox('Reference', order, format_func=label, key='ad_ref_'+regime)
    if mode == 'Scoreboard':
        groups = ['A','B','C'] if regime=='symmetric' else list(FAMILY)
        scope = st.radio('Show', ['Validation choices','All settings', *groups], horizontal=True,
                         key='ad_scope_'+regime,
                         format_func=lambda x: x+' · '+FAMILY[x] if x in FAMILY else x)
        if scope=='Validation choices':
            keys = shortlist
        else:
            keys = [k for k in data if k in config['settings'] and
                    (scope=='All settings' or config['settings'][k]['family']==scope)]
            st.caption('Sorted by test accuracy for exploration. Rankings here do not change the validation choices.')
        keys = list(dict.fromkeys([*keys, ref]))
    else:
        defaults = list(dict.fromkeys([best, *selected, baseline])) if regime!='human' else [
            choices['clean'], choices['symmetric'], best, baseline]
        chosen = st.multiselect('Methods', order, default=defaults, format_func=label, key='ad_lines_'+regime)
        keys = list(dict.fromkeys([ref, *chosen]))
        st.plotly_chart(curve(data, keys, ref if mode=='Gain' else None, config['budgets'], labeler=label),
                        width='stretch', config={'displaylogo':False})
    frame = table(config,data,ref,keys).sort_values('Accuracy (%)', ascending=False, kind='stable')
    st.dataframe(frame.reset_index(drop=True), hide_index=True, width='stretch',
                 column_config={k:st.column_config.NumberColumn(format='%.3f') for k in
                                ['Accuracy (%)','Gain (pp)','vs. control (pp)']})
    st.caption('Wins count matched budget, selection, feature and noise combinations. Budgets won compares '
               'the averages at each of the 20 budgets. Random averages ten shuffles per run. Runs are '
               'averaged before counting wins. They reuse test images and fixed clean and human labels.')
    st.caption('The matched control removes only the class adjustment for D or restores αG=0.4 for C. '
               'For B with λ=0.75 and α=1.25 it restores 13 neighbours. Blank means no such control is listed.')
    with st.expander('Which change helped?'):
        st.caption('Each setting is compared with its own control using the filters above. '
                   'A changes the blend, B changes only the neighbour count, C changes only the Global '
                   'exponent and D changes only the class adjustment. Each pair has equal weight.')
        st.dataframe(components(config,data), hide_index=True, width='stretch')
    with st.expander('What changed in A, B, C and D?'):
        st.markdown(EXPLANATION)
        st.markdown('**Locked validation choices**')
        st.table(pd.DataFrame([{'Family': f, 'Clean': label(p['clean']),
                                'Symmetric': label(p['symmetric']) if 'symmetric' in p else 'Not tested',
                                'Shared': label(p['joint']) if 'joint' in p else '—'}
                               for f,p in config['choices'].items()]))
    result = pd.DataFrame({'Budget':config['budgets'], **{label(k):data[k].mean(0) for k in keys}})
    l,r = st.columns(2)
    l.download_button('Download accuracies', result.to_csv(index=False), 'abcd_accuracies.csv', 'text/csv')
    r.download_button('Download scoreboard', frame.to_csv(), 'abcd_scoreboard.csv','text/csv')


EXPLANATION = r"""
Start with fixed features and the same labels for every classifier. Normalize each training feature to
$z_i$. Local measures variation left after subtracting the mean of the $k$ nearest other training images.
Global measures variation over the whole training pool.

$$D_L=\operatorname{Cov}(z_i-\operatorname{mean}_{t\in N_k(i)}z_t),\qquad D_G=\operatorname{Cov}(z_i).$$

For either matrix, let $\tau$ be its mean eigenvalue, $u$ divide by vector length, and $\bar z$ be the training mean.
Build a prototype from each represented class and score each test image separately.

$$v_i=u\left([(1-\lambda)D+\lambda\tau I]^{-\alpha}(z_i-\bar z)\right),\quad
\mu_c=u\left(\sum_{i\in L:y_i=c}v_i\right),\quad s_c(x)=v_x^\top\mu_c.$$

Pick the class with highest score. No test features enter the matrix estimate.

| Family | What changes | Reason |
|---|---|---|
| A · 15 | Blend Local and Global with $\beta=30,45,60,90,120$. | Check when to give Global more influence. |
| B · 36 | Local only. Vary $k=25,50,75$, shrinkage $\lambda=0.5,0.625,0.75$ and exponent $\alpha=0.75,1,1.125,1.25$. | Check whether more neighbours improve the covariance estimate. |
| C · 60 | Keep A and lower Global's exponent from 0.4 to 0.30, 0.325, 0.35 or 0.375. | Test a milder change to Global features. |
| D · 63 | Add a separate covariance correction per class on Local, Global or both. | Reduce the influence of directions with high variation within that class. |

For $B$ labels and $C$ possible classes, every blend uses $(1-r)s_L+rs_G$ with $r=B/(B+\beta C)$.
At 1,000 labels, 100 classes and $\beta=30$, Global receives 25%.
Blend 13 uses $(k,\lambda,\alpha)=(13,0.75,1.25)$. Blend 50 and Blend 100 use $(50,0.5,0.75)$
and $(100,0.5,0.75)$. Global has zero shrinkage. The original Local and Global both use
$\lambda=0,\alpha=0.25$.

For D, compute the population covariance $D_c$ of the transformed labeled features in each class.
With feature dimension $p$, replace the score on the adjusted side by
$v_x^\top(I+\rho pD_c)^{-1}\mu_c$ without another normalization.
A single labeled image gives $D_c=0$, so its prototype is unchanged.
D uses $\rho=0.0025,0.005,0.01$ on Local alone or blends with $\beta=30,60$.

The shared choice maximizes the mean of clean and symmetric validation accuracy.
The 100–2,000 label references come from the earlier 509-setting validation comparison.
CIFAR-100N is a separate transfer check. No settings are chosen on human labels in A–D.
"""
