"""Agreement of paired exports, every scorecard and actual chart values."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import evidence_panel as panel
from vast_herding_dashboard_20261120.test_direction_panel import figure

def verify():
    q,h=panel.paired()
    direct=panel.control_panel(q)
    assert len(q)==980 and len(h)==144 and len(direct)==460
    scores=panel.read('summary')
    for (metric,limit,m,k),t in scores.groupby(['metric','limit','method','reference']):
        df=q if metric=='1NN' else h[h.condition.isin(['clean','cifar100n'])]
        if metric=='MLP screen':df=h[h.condition.isin(['sym20','sym50'])]
        if k=='mix_unit':k='unit'
        assert k in df
        groups=df[df.budget.le(limit)&df[m].notna()&df[k].notna()]
        delta=(groups[m]-groups[k]).round(6)
        test=delta.groupby([groups.bank,groups.condition])
        z=t.set_index(['bank','condition']).sort_index()
        a=test.mean().reindex(z.index)
        assert a.notna().all()
        np.testing.assert_allclose(a,z.mean_pp,atol=1e-6)
        np.testing.assert_array_equal(test.apply(lambda v:v.gt(0).sum()).reindex(z.index),z.wins)
        np.testing.assert_array_equal(test.apply(lambda v:v.eq(0).sum()).reindex(z.index),z.ties)
    for c in q.condition.unique():
        data=panel.summary(q,h,c,panel.MAIN)
        assert len(data)==(8 if c=='cifar100n' else 10)
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Vote uncertainty').run()
    assert not app.exception and len(app.get('plotly_chart'))==2
    for b in ['byol','simclr','imagenet50']:
        app.selectbox(key='ev_bank').select(panel.study.NAMES[b]).run()
        cond=lambda t:t[t.bank.eq(b)&t.condition.eq('clean')].sort_values('budget')
        figure(app,panel.TITLES['feature'],cond(q).feature,1)
        figure(app,panel.TITLES['times'],cond(h).times)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    figure(app,panel.TITLES['times'],cond(h).times-cond(h).scalar)
    for option,m in [('Vote formula','effective'),('Coverage discount','added')]:
        app.selectbox(key='ev_group').set_value(option).run()
        figure(app,panel.TITLES[m],cond(q)[m]-cond(q).scalar,1)
    app.selectbox(key='ev_group').set_value('Original kernels').run()
    for k in panel.previous.BASES:
        app.selectbox(key='ev_kernel').set_value(k).run()
        t=cond(direct[direct.kernel.eq(k)])
        figure(app,panel.TITLES['feature'],t.feature-t.unit)
        figure(app,panel.TITLES['times'],t.times-t.unit)
    app.selectbox(key='ev_case').set_value('sym50').run()
    assert not app.exception and len(app.get('plotly_chart'))==2
    u=h.query('bank=="imagenet50" and condition=="sym50"').sort_values('budget')
    figure(app,panel.TITLES['feature'],u.feature-u.scalar)
    figure(app,panel.TITLES['times'],u.times-u.scalar)
    app.selectbox(key='ev_bank').select(panel.study.NAMES['barlow']).run()
    app.selectbox(key='ev_case').set_value('asym40').run()
    assert not app.exception and len(app.get('plotly_chart'))==1
    app.selectbox(key='ev_case').set_value('cifar100n').run()
    assert not app.exception and len(app.get('plotly_chart'))==2
    t=q.query('bank=="barlow" and condition=="cifar100n"').sort_values('budget')
    u=h.query('bank=="barlow" and condition=="cifar100n"').sort_values('budget')
    figure(app,panel.TITLES['times'],u.times-u.scalar)
    figure(app,panel.TITLES['times'],t.times-t.scalar,1)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert 'Feature votes with discount' in app.markdown[-1].value and not app.exception
    print('Verified vote uncertainty across five banks, all regimes, paired results, both heads and direct selector controls.')
if __name__=='__main__':verify()
