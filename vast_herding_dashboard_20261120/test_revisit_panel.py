"""Read every paired statistic and check actual plotted values of the new selectors."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import revisit_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h=p.paired()
    assert len(q)==580 and len(h)==24
    ref=pd.read_csv(p.ev.ROOT/'revisit_comparisons.csv')
    for (head,limit,m,r),g in ref.groupby(['metric','limit','method','reference']):
        d=q if head=='1NN' else h
        if r not in d:continue
        t=d[d.budget.le(limit)&d[m].notna()&d[r].notna()]
        expected=g.set_index(p.KEY[:2]).sort_index()
        diffs=(t[m]-t[r]).round(6)
        scores=diffs.groupby([t.bank,t.condition])
        np.testing.assert_allclose(scores.mean().reindex(expected.index),expected.mean_pp,atol=1e-6)
        np.testing.assert_array_equal(scores.apply(lambda u:u.gt(0).sum()).reindex(expected.index),expected.wins)
    for b in p.ev.FOCUS:
        for c in p.ev.study.conditions(b):
            for key,arms in p.GROUPS.items():
                if c not in p.PILOT and key=='Region cap':continue
                frame=p.scoreboard(q,h,c,arms)
                assert not frame.empty
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=80).run()
    app.segmented_control(key='cova_study').set_value('Revisiting neighborhoods').run()
    assert not app.exception and len(app.get('plotly_chart'))==1,app.exception
    clean=q[q.bank.eq('byol')&q.condition.eq('clean')].sort_values('budget')
    figure(app,p.TITLES['separated'],clean.separated)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','sym20'),('simclr','cifar100n'),('imagenet50','sym50')]:
        app.selectbox(key='revisit_bank').set_value(b).run()
        app.selectbox(key='revisit_case').set_value(c).run()
        for group,arms in p.GROUPS.items():
            app.selectbox(key='revisit_group').set_value(group).run()
            assert not app.exception and len(app.get('plotly_chart'))==2,app.exception
            r='missing_class' if group=='Vote decay' else 'disagreement'
            app.selectbox(key='direction_ref_revisit_'+r).set_value('originals').run()
            for i,d in enumerate([h,q]):
                s=d[d.bank.eq(b)&d.condition.eq(c)].sort_values('budget')
                for m in p.ev.available(s,arms):
                    figure(app,p.TITLES[m],s[m]-s.originals,i)
    app.selectbox(key='revisit_case').set_value('asym40').run()
    assert not app.exception and len(app.get('plotly_chart'))==1
    print('Revisit dashboard, paired scores, gains and classifier controls passed')


if __name__=='__main__':
    check()
