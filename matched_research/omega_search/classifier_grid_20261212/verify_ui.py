"""Smoke-test every selector and each measured point against the dashboard export."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from vast_herding_dashboard_20261120 import classifier_comparison as app


def check():
    data=pd.read_csv(app.SOURCE)
    assert set(data.bank)=={k for mapping in app.BANKS.values() for k in mapping}
    assert not data.duplicated(['bank','condition','draw','budget','method']).any()
    assert data.five_nn.isna().equals(data.fitted_count.lt(5))
    assert data[['local','global','one_nn','mlp']].notna().all().all()
    assert len(data)==6085 and data.five_nn.count()==6077
    assert data.npc_linear.notna().equals(data.method.eq('npc'))
    assert data.loc[data.method.eq('npc') & data.mlp.notna(),'mlp'].ne(data.npc_linear).any()
    n=0
    for (_,_,_),d in data.groupby(['bank','condition','draw']):
        radii=app.radius_options(d)
        assert list(radii)[0]=='pc_calibrated'
        assert {'pc_calibrated','probcover','maxherding','uherding'}<=set(d.method)
        if d.bank.iloc[0] not in ['stl10','tinyimagenet']:
            assert 'npc' in set(d.method)
        for m,sub in d.groupby('method'):
            sub=sub.sort_values('budget')
            expected=1400 if m=='pc_tuned' or sub.bank.iloc[0] in ['stl10','tinyimagenet'] else 2000
            if m=='npc' and sub.bank.iloc[0]=='imagenet50' and sub.condition.iloc[0]=='asym50':
                expected=1500
            assert sub.budget.tolist()==list(range(100,expected+1,100))
            f=app.plot(sub,compact=True)
            assert len(f.data)==5
            for (head,(name,_,_)),trace in zip(app.STYLES.items(),f.data):
                assert trace.name==name and trace.connectgaps is False and trace.line.dash=='solid'
                np.testing.assert_array_equal(trace.x,sub.budget)
                np.testing.assert_allclose(trace.y,sub[head],rtol=0,atol=0,equal_nan=True)
                np.testing.assert_array_equal(trace.customdata[:,0],sub.fitted_count)
            n+=len(sub)
    assert n==len(data)
    a=AppTest.from_file(str(app.SOURCE.with_name('classifier_tab.py')),default_timeout=35).run()
    def page(count,split=True):
        assert not a.exception,a.exception
        charts=a.get('plotly_chart')
        assert len(charts)==count
        for c in charts:
            p=json.loads(c.proto.spec)
            assert len(p['data'])==5
            assert ('yaxis5' in p['layout'])==split
    page(4)
    assert any('Chen-style' in m.value for m in a.markdown)
    assert a.selectbox(key='heads_condition').value=='clean'
    for b in ['simclr','barlow','moco','byol']:
        a.selectbox(key='heads_bank').set_value(b).run()
        a.selectbox(key='heads_condition').set_value('cifar100n').run()
        page(4)
    a.selectbox(key='heads_dataset').set_value('ImageNet50').run()
    a.selectbox(key='heads_condition').set_value('asym50').run()
    a.segmented_control(key='heads_acquisition').set_value('npc').run()
    page(1)
    assert len(a.dataframe[0].value)==15 and any('zero images' in s.value for s in a.caption)
    a.toggle(key='heads_separate').set_value(False).run()
    page(1,False)
    a.segmented_control(key='heads_acquisition').set_value('probcover').run()
    a.selectbox(key='heads_radius_imagenet50').set_value('pc_tuned').run()
    assert any('Exploratory only' in s.value for s in a.caption)
    page(1,False)
    a.segmented_control(key='heads_acquisition').set_value('all').run()
    for ds in ['Tiny ImageNet','STL-10']:
        a.selectbox(key='heads_dataset').set_value(ds).run()
        a.selectbox(key='heads_condition').set_value('sym30').run()
        page(3,False)
    a.selectbox(key='heads_draw').set_value(22).run()
    page(3,False)
    print('Verified',n,'budget rows across',data.groupby(['bank','condition','draw']).ngroups,
          'bank/label settings, five traces, both layouts, all datasets and sparse NPC points.')


if __name__=='__main__':
    check()
