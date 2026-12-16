"""Verify plotted values, synthetic coverage, paired summaries and the live routing."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import evidence_panel as ev, vote_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def verify():
    q, h, records = p.paired(*ev.paired())
    assert len(q)==980 and len(h)==70 and len(records)==4580
    totals = pd.concat([p.read('summary'),p.read('online_summary'),p.read('online_mlp_summary'),p.read('other_summary')])
    for (head, limit, method, ref), part in totals.groupby(['metric','limit','method','reference']):
        data = q if head=='1NN' else h
        selected = data[data.budget.le(limit)&data[method].notna()&data[ref].notna()]
        full = selected.groupby(['bank','condition']).budget.transform('size').eq(limit//100)
        if not full.all():
            # Released U-Herding ends at 1,400 for SimCLR and ImageNet50.
            assert ref == 'published' and limit == 2000 and selected.loc[~full, 'budget'].max() == 1400
            selected = selected[full]
        d = (selected[method]-selected[ref]).round(6)
        groups = d.groupby([selected.bank,selected.condition])
        score = part.set_index(['bank','condition']).sort_index()
        assert set(score.index)==set(groups.groups)
        np.testing.assert_allclose(score.mean_pp, groups.mean().reindex(score.index), atol=1e-6)
        np.testing.assert_array_equal(score.wins, groups.apply(lambda x:x.gt(0).sum()).reindex(score.index))
    for c in q.condition.unique():
        for group in p.GROUPS:
            if group in ['Vote distances','Class counts','Reliability'] and c not in ['clean','cifar100n']:
                continue
            assert not p.scoreboard(q,h,c,p.GROUPS[group]).empty
    assert len(p.rates(q))==12
    app = AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=75).run()
    app.segmented_control(key='cova_study').set_value('Vote uncertainty').run()
    app.selectbox(key='ev_bank').select(ev.study.NAMES['byol']).run()
    app.selectbox(key='ev_group').set_value('Vote follow-ups').run()
    assert not app.exception and len(app.get('plotly_chart'))==2, app.exception
    def selected(df,b='byol',c='clean'):
        return df[df.bank.eq(b)&df.condition.eq(c)].sort_values('budget')
    figure(app,p.TITLES['pc65'],selected(h).pc65)
    figure(app,p.TITLES['pc65'],selected(q).pc65,1)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for group, methods in p.GROUPS.items():
        app.selectbox(key='ev_follow').set_value(group).run()
        assert not app.exception, app.exception
        ref = {'Immediate timing':'now3','Label-free overlap':'scalar'}.get(group, 'times')
        have_neural = group != 'Class counts'
        assert len(app.get('plotly_chart'))==1+have_neural
        for m in methods:
            figure(app, p.TITLES[m], selected(q)[m]-selected(q)[ref], int(have_neural))
            if m in h:
                figure(app, p.TITLES[m], selected(h)[m]-selected(h)[ref])
    app.selectbox(key='ev_follow').set_value('Immediate timing').run()
    app.selectbox(key='direction_ref_vote_follow_Immediate timing').set_value('originals').run()
    figure(app,p.TITLES['instantf'],selected(h).instantf-selected(h).originals)
    app.selectbox(key='ev_case').set_value('cifar100n').run()
    assert not app.exception and len(app.get('plotly_chart'))==2,app.exception
    app.selectbox(key='ev_case').set_value('sym40').run()
    app.selectbox(key='ev_follow').set_value('Shortlist').run()
    assert not app.exception and len(app.get('plotly_chart'))==1,app.exception
    for b in ['simclr','imagenet50']:
        app.selectbox(key='ev_bank').select(ev.study.NAMES[b]).run()
        app.selectbox(key='ev_case').set_value('asym20').run()
        app.selectbox(key='ev_follow').set_value('Label-free overlap').run()
        assert not app.exception and len(app.get('plotly_chart'))==1,app.exception
        d = selected(q,b,'asym20')
        figure(app,p.TITLES['meanf'],d.meanf-d.scalar)
    for b in ['moco','barlow']:
        app.selectbox(key='ev_bank').select(ev.study.NAMES[b]).run()
        app.selectbox(key='ev_case').set_value('clean').run()
        assert not app.exception and len(app.get('plotly_chart'))==1,app.exception
        app.selectbox(key='direction_ref_vote_follow_Immediate timing').set_value('now3').run()
        d = selected(q,b)
        figure(app,p.TITLES['instantf'],d.instantf-d.now3)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Immediate timing' in app.markdown[-1].value
    print('Verified 4,580 1NN and 280 neural points, two BYOL radii, every score and all six groups.')


if __name__ == '__main__':
    verify()
