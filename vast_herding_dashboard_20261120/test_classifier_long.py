"""Temporal slicing, cross-page alignment and no MLP imputations."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import classifier_comparison as app

def check():
    df=app.measurements()
    assert len(df[df.budget<=2000])==2315
    assert not df.duplicated(['bank','condition','method','budget']).any()
    assert df[['local','global','one_nn']].notna().all().all()
    extended=df[df.budget>2000]
    for (_,_,m),g in extended.groupby(['bank','condition','method']):
        assert g.budget.tolist()==list(range(2500,10001,500))[:len(g)]
        if m in ('probcover','maxherding'):assert len(g)==16
    clean=df[(df.bank=='byol') & (df.condition=='clean')]
    random=app.random_scores(clean)
    assert len(random)==36 and random.budget.max()==10000
    chart=app.plot(random,['one_nn','local'],'one_nn')
    np.testing.assert_array_equal(chart.data[0].y,0)
    assert chart.data[0].x[-1]==10000
    t=AppTest.from_file(str(HERE/'classifier_tab.py'),default_timeout=20).run()
    assert not t.exception
    t.segmented_control(key='heads_acquisition').set_value('random').run()
    assert not t.exception and t.selectbox(key='heads_budget').value==10000
    t.segmented_control(key='heads_horizon').set_value('2,500–10,000').run()
    assert not t.exception and len(t.selectbox(key='heads_budget').options)==16
    t.segmented_control(key='heads_horizon').set_value('100–2,000').run()
    assert not t.exception and len(t.selectbox(key='heads_budget').options)==20
    for name in ('2,500–6,000','6,500–10,000'):
        t.segmented_control(key='heads_horizon').set_value(name).run()
        assert not t.exception and len(t.selectbox(key='heads_budget').options)==8
    print('Published acquisition pairs and budget controls verified.')
if __name__=='__main__':check()
