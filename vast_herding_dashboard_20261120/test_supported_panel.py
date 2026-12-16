"""Inspect the reference switch and validate every paired comparison under noise."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import supported_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h=p.paired()
    totals=pd.concat([pd.read_csv(p.ev.ROOT/f'{name}_summary.csv')
                      for name in ['supported','supported_extra','supported_mlp']])
    for (head,limit,m,r),part in totals.groupby(['metric','limit','method','reference']):
        s=q if head=='1NN' else h
        s=s[s.budget.le(limit)&s[m].notna()&s[r].notna()]
        d=(s[m]-s[r]).round(6)
        groups=d.groupby([s.bank,s.condition])
        keep=groups.size().eq(limit//100)
        expected=part.set_index(p.KEY[:2]).sort_index()
        assert set(expected.index)==set(keep[keep].index)
        np.testing.assert_allclose(groups.mean().reindex(expected.index),expected.mean_pp,atol=1e-6)
        np.testing.assert_array_equal(groups.apply(lambda v:v.gt(0).sum()).reindex(expected.index),expected.wins)
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=70).run()
    app.segmented_control(key='cova_study').set_value('Vote uncertainty').run()
    app.selectbox(key='ev_bank').select(p.ev.study.NAMES['byol']).run()
    app.selectbox(key='ev_group').set_value('Immediate product').run()
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','clean'),('simclr','cifar100n'),('imagenet50','clean'),('imagenet50','sym40')]:
        app.selectbox(key='ev_bank').select(p.ev.study.NAMES[b]).run()
        app.selectbox(key='ev_case').set_value(c).run()
        app.selectbox(key='ev_group').set_value('Immediate product').run()
        assert not app.exception,app.exception
        for r in ['originals','times','now3']:
            app.selectbox(key='direction_ref_supported').set_value(r).run()
            i=0
            for data in [h,q]:
                v=data[data.bank.eq(b)&data.condition.eq(c)].sort_values('budget')
                if not len(v):continue
                for m in p.ev.available(v,p.ARMS):
                    figure(app,p.NAMES[m],v[m]-v[r],i)
                i+=1
            assert len(app.get('plotly_chart'))==i
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and '#### Immediate product' in app.markdown[-1].value
    print('Immediate product timing, summaries, membership and measured charts passed')


if __name__=='__main__':
    check()
