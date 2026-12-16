"""Check observed gains, panel scores and chart values on clean, human and synthetic labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import target_panel as panel
from vast_herding_dashboard_20261120.test_direction_panel import figure

def check():
    q,heads=panel.paired()
    validation=panel.validation()
    direct=panel.direct(q)
    guarded,guarded_mlp=panel.checked_guard(q,heads)
    assert len(guarded)==980 and len(guarded_mlp)==126
    assert len(q)==980 and len(heads)==126 and len(direct)==460
    keys=['bank','condition']
    stored=pd.read_csv(panel.ROOT/'cv_summary.csv')
    for (m,k),t in stored.groupby(['method','reference']):
        s=q[q.budget.le(1400)&q[m].notna()]
        d=(s[m]-s[k]).round(6)
        g=d.groupby([s.bank,s.condition])
        saved=t.set_index(keys).sort_index()
        assert g.mean().index.equals(saved.index)
        np.testing.assert_allclose(g.mean(),saved.mean_pp,atol=1e-6)
        np.testing.assert_array_equal(g.apply(lambda x:x.gt(0).sum()),saved.wins)
        np.testing.assert_array_equal(g.apply(lambda x:x.eq(0).sum()),saved.ties)
    for c,n in [('clean',5),('cifar100n',4)]:
        for group,arms in panel.GROUPS.items():
            summary=panel.summary(q,heads,c,arms)
            assert len(summary)==3*n and len(panel.diagnostics(validation,'simclr',c,arms))==3
        assert len(panel.kernel_table(direct,c))==3*n-2
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Shared votes + discount').run()
    app.segmented_control(key='dir_family').set_value('Target agreement').run()
    assert not app.exception and len(app.get('plotly_chart'))==2 and len(app.dataframe)==2
    app.selectbox(key='dir_bank').select(panel.study.NAMES['imagenet50']).run()
    cond=lambda t:t.query('bank=="imagenet50" and condition=="clean"').sort_values('budget')
    figure(app,panel.TITLES['lead'],cond(heads).lead)
    figure(app,panel.TITLES['leading'],cond(q).leading,1)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    figure(app,panel.TITLES['lead'],cond(heads).lead-cond(heads).scalar)
    app.selectbox(key='target_group').set_value('Within batch').run()
    assert not app.exception and len(app.dataframe)==2
    figure(app,panel.TITLES['guard'],cond(guarded_mlp).guard-cond(guarded_mlp).now3)
    figure(app,panel.TITLES['stop'],cond(guarded_mlp).stop-cond(guarded_mlp).now3)
    figure(app,panel.TITLES['guard'],cond(guarded).guard-cond(guarded).now3,1)
    app.selectbox(key='target_group').set_value('Volume correction').run()
    figure(app,panel.TITLES['cap'],cond(q).cap-cond(q).scalar,len(app.get('plotly_chart'))-1)
    app.selectbox(key='target_group').set_value('Nearest match').run()
    figure(app,panel.TITLES['mismatch'],cond(q).mismatch-cond(q).scalar)
    app.selectbox(key='target_group').set_value('Original kernels').run()
    for k in panel.BASES:
        app.selectbox(key='target_base').set_value(k).run()
        t=cond(direct[direct.kernel.eq(k)])
        figure(app,panel.TITLES['leading'],t.leading-t.unit)
    app.selectbox(key='dir_bank').select(panel.study.NAMES['barlow']).run()
    app.selectbox(key='dir_case').set_value('cifar100n').run()
    app.selectbox(key='target_group').set_value('Original kernels').run()
    assert not app.exception and len(app.selectbox(key='target_base').options)==2
    app.selectbox(key='dir_case').set_value('sym40').run()
    assert not app.exception and len(app.get('plotly_chart'))==1
    app.selectbox(key='target_group').set_value('Class votes').run()
    t=q.query('bank=="barlow" and condition=="sym40"').sort_values('budget')
    figure(app,panel.TITLES['lead'],t.lead-t.scalar)
    assert len(app.dataframe[0].value)==10
    app.selectbox(key='target_group').set_value('Within batch').run()
    assert len(app.dataframe)==1 and len(app.get('plotly_chart'))==1
    figure(app,panel.TITLES['guard'],np.zeros(20))
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Lead over runner-up' in app.markdown[-1].value
    print('All weight tables, clean/observed/noise curves, kernel controls and actual MLP pairs passed.')

if __name__=='__main__':check()
