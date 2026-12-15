"""All 4,900 scores and paired gains, default conditions and plotted differences."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import noise_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def check():
    f,raw=ui.read()
    saved=pd.read_csv(ui.study.ROOT/'noise_scores.csv')
    assert len(saved)==49*5*8
    assert len(raw)==4900
    t=f[f.budget.le(1400)]
    for m in ui.ARMS:
        assert len(ui.breakdown(f,m))==19
        for r in saved.reference.unique():
            stats=saved[saved.method.eq(m)&saved.reference.eq(r)].set_index(['bank','condition']).sort_index()
            gain=(t[m]-t[r]).round(6).groupby([t.bank,t.condition])
            np.testing.assert_allclose(stats.mean_pp,gain.mean(),atol=1e-6)
            np.testing.assert_array_equal(stats.wins,gain.apply(lambda v:v.gt(0).sum()))
            np.testing.assert_array_equal(stats.ties,gain.apply(lambda v:v.eq(0).sum()))
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=50).run()
    app.segmented_control(key='cova_study').set_value('Closer votes').run()
    assert not app.exception and len(app.dataframe)==3
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,label in ui.study.NAMES.items():
        app.selectbox(key='noisec_bank').select(label).run()
        app.selectbox(key='noisec_case').set_value('sym40').run()
        assert not app.exception
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)['data']
        q=f[f.bank.eq(b)&f.condition.eq('sym40')].sort_values('budget')
        assert len(fig)==7 and len(q)==20
        trace=next(e for e in fig if e['legendgroup']==ui.ARMS['smooth'])
        np.testing.assert_allclose(numbers(trace['y']),q.smooth-q.fine_pc,atol=1e-5)
    app.selectbox(key='noisec_bank').select(ui.study.NAMES['imagenet50']).run()
    app.selectbox(key='noisec_case').set_value('asym50').run()
    assert not app.exception
    app.selectbox(key='noisec_bank').select(ui.study.NAMES['byol']).run()
    app.selectbox(key='noisec_case').set_value('cifar100n').run()
    assert not app.exception
    print('Validated 4,900 closer-vote points, eight paired comparisons, all feature banks and human noise.')

if __name__=='__main__':check()
