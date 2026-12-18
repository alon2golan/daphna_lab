"""Validate published primary windows and Streamlit state across A–D filters."""
from pathlib import Path
import json
import sys
import numpy as np
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import neighbour_interpolation as ab


def check():
    cfg, scores = ab.load(ab.FILE.stat().st_mtime_ns)
    assert scores.shape == (3,181,3,3,6,20)
    assert len(set(ab.name(cfg,k) for k in cfg['keys'])) == 181
    assert len(cfg['settings']) == 174
    for case,n,wins,gain,budgets in [('clean',180,115,.11376,16),('sym',720,533,.05703,15),
                                     ('human',120,66,.02320,12)]:
        data = ab.select(cfg,scores,case=case)
        assert all(d.size==n for d in data.values())
        assert len(data)==(118 if case=='sym' else 181)
        ref = ab.OLD[ab.group(case)]
        key = cfg['choices']['all'][{'human':'joint','sym':'symmetric','clean':'clean'}[case]]
        row = ab.table(cfg,data,ref,[key]).iloc[0]
        assert row['Wins']==f'{wins}/{n}' and row['Budgets won']==f'{budgets}/20'
        assert abs(row['Gain (pp)']-gain)<.00002
        replays = [ab.select(cfg,scores,case=case,run=r)[key] for r in ('main','one','two')]
        np.testing.assert_allclose(data[key],np.mean(replays,axis=0))
        if case!='sym':
            pairs = ab.components(cfg,data).set_index('Change')['Settings improved']
            assert pairs['D · Add class covariance']==('63/63' if case=='clean' else '0/63')
    a = AppTest.from_file(str(HERE/'neighbour_ablations_tab.py'),default_timeout=30)
    a.query_params['study']='abcd'
    a.run()
    assert not a.exception and a.dataframe[0].value.iloc[0]['Wins']=='115/180'
    for case in ('sym','sym30','human','clean'):
        a.selectbox(key='ad_case').select(case).run()
        assert not a.exception and len(a.get('plotly_chart'))==1
        chart=json.loads(a.get('plotly_chart')[0].proto.spec)
        assert chart['data'][0]['x']==list(range(100,2001,100))
        if case.startswith('sym'):
            assert not any(t['name'].startswith('D ·') for t in chart['data'])
    a.segmented_control(key='ad_mode').set_value('Scoreboard').run()
    a.radio(key='ad_scope_clean').set_value('D').run()
    assert not a.exception and len(a.dataframe[0].value)==64
    a.selectbox(key='ad_case').select('sym').run()
    a.radio(key='ad_scope_symmetric').set_value('All settings').run()
    assert not a.exception and len(a.dataframe[0].value)==112
    a.selectbox(key='ad_case').select('human').run()
    a.selectbox(key='ad_bank').select('imagenet50').run()
    assert not a.exception and a.selectbox(key='ad_case').value!='human'
    a.segmented_control(key='ad_mode').set_value('Accuracy').run()
    a.selectbox(key='ad_method').select('pc').run()
    a.selectbox(key='ad_run').select('repeats').run()
    assert not a.exception and len(a.get('plotly_chart'))==1
    print('A–D choices, coverage, comparisons and filters verified.')


if __name__=='__main__':
    check()
