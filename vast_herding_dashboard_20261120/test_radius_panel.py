"""Check new plotted deltas, frozen validation choices and stronger references."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import radius_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def check():
    q,chosen=ui.read()
    fits=ui.study.read_mlp(q)
    assert len(fits)==672
    for b,label in ui.study.NAMES.items():
        frame=q[q.bank.eq(b)]
        paths=pd.read_csv(ui.study.ROOT/f'scale_scores_{b}.csv')
        order=paths[paths.method.eq('plain') & paths.condition.eq('clean') & paths.budget.le(1400)]
        assert order.groupby('radius').one_nn.mean().idxmax()==round(1000*ui.study.FINE[b])
        for m in ('plain',*ui.LEADS):
            new=paths[paths.method.eq(m)&paths.radius.eq(round(chosen.loc[b,m]*1000))]
            paired=frame.merge(new,on=['bank','condition','budget'],validate='one_to_one')
            assert len(paired)==len(frame)
            np.testing.assert_allclose(paired['val_'+m],paired.one_nn,atol=1e-6)
        for case in ui.study.conditions(b):
            part=frame[frame.condition.eq(case)&frame.budget.le(1400)]
            np.testing.assert_array_equal(part.best3,part[['plain','probcover','uherding','maxherding','fine_pc']].max(axis=1))
            assert len(ui.table(part,ui.EXTRA))==len(ui.EXTRA)
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=40).run()
    app.segmented_control(key='cova_study').set_value('Radius checks').run()
    assert not app.exception and len(app.dataframe)==3
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,label in ui.study.NAMES.items():
        app.selectbox(key='radius_bank').select(label).run()
        assert not app.exception
        part=q[q.bank.eq(b)&q.condition.eq('clean')].sort_values('budget')
        for i,group in enumerate(ui.VIEWS):
            app.segmented_control(key='radius_check').set_value(group).run()
            assert not app.exception
            fig=json.loads(app.get('plotly_chart')[0].proto.spec)['data']
            key=list(ui.VIEWS[group])[0]
            assert fig[-2]['legendgroup']==ui.VIEWS[group][key]
            assert list(fig[-2]['x'])==ui.cov.BUDGETS
            np.testing.assert_allclose(numbers(fig[-2]['y']),part[key]-part.fine_pc,atol=1e-5)
    app.selectbox(key='radius_case').set_value('asym50').run()
    assert not app.exception
    app.selectbox(key='radius_bank').select(ui.study.NAMES['byol']).run()
    app.selectbox(key='radius_case').set_value('cifar100n').run()
    assert not app.exception and len(app.dataframe[2].value)==4
    print('Confirmed all 105 validation choices and alternatives, stronger references, four graph checks on five banks.')

if __name__=='__main__':check()
