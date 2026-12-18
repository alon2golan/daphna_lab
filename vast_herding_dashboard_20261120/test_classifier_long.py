"""Paired classifier histories, budget filtering, and cross-acquisition persistence."""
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
    focused=app.plot(random[random.budget<=2000],['local'],short=True)
    assert focused.layout.xaxis.tickvals[-1]==2000 and focused.layout.xaxis.range[1]<2100
    all_rows=pd.concat([df,*[app.random_scores(g) for _,g in df.groupby(['bank','condition'])]])
    paired=app.add_candidates(all_rows)
    assert len(paired)==5183 and paired[app.NEW_HEADS].notna().all().all()
    assert len(paired[paired.budget<=2000])==2895
    wrong=random.iloc[[0]].copy()
    wrong["membership_key"]="mismatched"
    try:app.add_candidates(wrong)
    except ValueError:pass
    else:raise AssertionError('Mismatched labeled sets accepted')
    t=AppTest.from_file(str(HERE/'classifier_tab.py'),default_timeout=20).run()
    assert not t.exception
    assert t.segmented_control(key='heads_range').value=='Full range'
    assert len(t.selectbox(key='heads_budget').options)==36
    assert set(app.NEW_HEADS)<=set(t.multiselect[0].value)
    subset=['local75','class_cov','one_nn']
    t.multiselect[0].set_value(subset).run()
    t.selectbox(key='heads_reference_v3').select('local75').run()
    t.segmented_control(key='heads_acquisition_v2').set_value('random').run()
    assert not t.exception and t.selectbox(key='heads_random_budget').value==25000
    assert t.multiselect[0].value==subset and t.selectbox(key='heads_reference_v3').value=='local75'
    t.segmented_control(key='heads_view').set_value('Accuracy vs. reference').run()
    assert not t.exception and len(t.selectbox(key='heads_random_budget').options)==51
    t.segmented_control(key='heads_range').set_value(app.SHORT).run()
    assert len(t.selectbox(key='heads_random_budget').options)==20
    assert t.selectbox(key='heads_random_budget').value==2000
    t.multiselect[0].set_value(['blend30','local75','supervised']).run()
    for method in ['npc','maxherding','uherding','probcover']:
        t.segmented_control(key='heads_acquisition_v2').set_value(method).run()
        assert not t.exception and t.multiselect[0].value==['blend30','local75']
        assert len(t.selectbox(key='heads_budget').options)==20
        assert t.selectbox(key='heads_reference_v3').value=='local75'
        assert t.dataframe[0].value['Wins'].str.endswith('/20').all()
    t.segmented_control(key='heads_acquisition_v2').set_value(app.COMPARE).run()
    assert not t.exception and t.dataframe[-1].value['Budget'].max()==2000
    t.segmented_control(key='heads_acquisition_v2').set_value('random').run()
    assert t.multiselect[0].value==['blend30','local75','supervised']
    t.multiselect[0].set_value([]).run()
    t.segmented_control(key='heads_acquisition_v2').set_value('maxherding').run()
    assert not t.exception and t.multiselect[0].value==[]
    t.multiselect[0].set_value(['blend30','one_nn']).run()
    t.segmented_control(key='heads_view').set_value('Pseudocode').run()
    t.segmented_control(key='heads_view').set_value('Accuracy').run()
    assert not t.exception and t.multiselect[0].value==['blend30','one_nn']
    print('Verified paired results, persistent classifier choices and both budget ranges.')
if __name__=='__main__':check()
