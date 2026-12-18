"""Full budget display, cross-page alignment and no MLP imputations."""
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
    assert random.budget.tolist()==app.BUDGETS + list(range(11000,25001,1000))
    old=pd.concat([pd.read_csv(app.RANDOM),app.extended().query("method=='random' and condition=='clean'")])
    both=old.merge(random,on=app.classifier_sync.PAIRS,validate='1:1')
    assert len(both)==36
    for metric in ['local','global','one_nn']:
        np.testing.assert_allclose(both[metric+'_x'],both[metric+'_y'])
    assert {'mlp','supervised','itai'} <= set(random.columns)
    assert app.random_scores(df.query("bank=='byol' and condition=='cifar100n'")).budget.tolist()==random.budget.tolist()
    chart=app.plot(random,['one_nn','local'],'one_nn')
    np.testing.assert_array_equal(chart.data[0].y,0)
    assert chart.data[0].x[-1]==25000
    partial=app.plot(random[random.budget<=2000],['local'])
    assert partial.layout.xaxis.range==chart.layout.xaxis.range
    assert partial.layout.xaxis.tickvals[0]==100 and partial.layout.xaxis.tickvals[-1]==25000
    assert partial.data[0].x[-1]==2000
    t=AppTest.from_file(str(HERE/'classifier_tab.py'),default_timeout=20).run()
    assert not t.exception
    assert all(widget.label!='Budget range' for widget in t.segmented_control)
    assert len(t.selectbox(key='heads_budget').options)==36
    t.segmented_control(key='heads_acquisition_v2').set_value('random').run()
    assert not t.exception and t.selectbox(key='heads_random_budget').value==25000
    t.segmented_control(key='heads_view').set_value('Accuracy vs. reference').run()
    assert not t.exception and len(t.selectbox(key='heads_random_budget').options)==51
    assert all(widget.label!='Budget range' for widget in t.segmented_control)
    print('Verified paired results and full-range charts without budget buttons.')
if __name__=='__main__':check()
