"""Recompute paired summaries and check live widget transitions with Streamlit."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import angular_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h=p.paired()
    assert len(q)==980 and len(h)==70
    files=['angular_summary','angular_extra_summary','angular_mlp_summary']
    stats=pd.concat([pd.read_csv(p.ev.ROOT/(f+'.csv')) for f in files])
    for (head,limit,m,r),g in stats.groupby(['metric','limit','method','reference']):
        d=q if head=='1NN' else h
        selected=d[d.budget.le(limit)&d[m].notna()&d[r].notna()]
        expected=g.set_index(p.KEY[:2]).sort_index()
        diffs=(selected[m]-selected[r]).round(6)
        scores=diffs.groupby([selected.bank,selected.condition])
        complete=scores.size().eq(limit//100)
        assert set(expected.index)==set(complete[complete].index)
        np.testing.assert_allclose(scores.mean().reindex(expected.index),expected.mean_pp,atol=1e-6)
        np.testing.assert_array_equal(scores.apply(lambda u:u.gt(0).sum()).reindex(expected.index),expected.wins)
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=75).run()
    app.segmented_control(key='cova_study').set_value('Angular overlap').run()
    assert not app.exception and len(app.get('plotly_chart'))==2,app.exception
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','clean'),('simclr','cifar100n'),('imagenet50','clean'),('moco','clean'),('barlow','asym20')]:
        app.selectbox(key='angular_bank').set_value(b).run()
        app.selectbox(key='angular_case').set_value(c).run()
        assert not app.exception,app.exception
        for r in ['originals','now3']:
            app.selectbox(key='direction_ref_angular').set_value(r).run()
            i=0
            for data in [h,q]:
                t=data[data.bank.eq(b)&data.condition.eq(c)].sort_values('budget')
                if not len(t):continue
                for m in p.ev.available(t,p.ARMS):
                    figure(app,p.NAMES[m],t[m]-t[r],i)
                i+=1
            assert len(app.get('plotly_chart'))==i
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception
    print('Angular paired comparisons, reference switches and 1NN/MLP plots passed')


if __name__=='__main__':
    check()
