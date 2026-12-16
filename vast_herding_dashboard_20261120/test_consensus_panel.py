"""Exercise the recovered reference, scorecard and plotted paired differences."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import consensus_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,a,n,methods=p.paired()
    assert len(methods)==20
    audit=pd.read_csv(p.ev.ROOT/'consensus_audit.csv')
    for (head,b,c),rows in audit.groupby(['metric','bank','condition']):
        g=a if head=='1NN' else n
        g=g[g.bank.eq(b)&g.condition.eq(c)]
        for r in rows.itertuples():
            d=(g[r.method]-g[r.reference]).round(6)
            assert d.gt(0).sum()==r.wins and d.eq(0).sum()==r.ties and len(d)==r.n==14
            assert abs(d.mean()-r.mean_pp)<1e-6
    card=p.both(a,n,methods,'clean').set_index('Selector')
    assert card.loc['Consensus margin','Both wins']==22 and card.Pairs.eq(42).all()
    assert card.loc['Immediate product','MLP without published U'].startswith('27/42')
    assert card.loc['Immediate product','MLP'].startswith('21/42')
    assert p.both(a,n,methods,'cifar100n').Pairs.eq(28).all()
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=60).run()
    app.segmented_control(key='cova_study').set_value('Calibrated margin').run()
    assert not app.exception and len(app.dataframe)==2
    for i,frame in enumerate([n,q]):
        g=frame[frame.bank.eq('byol')&frame.condition.eq('clean')].sort_values('budget')
        for m in ['consensus','calibrated','published']:
            figure(app,p.NAMES[m],g[m],i)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','clean'),('simclr','cifar100n'),('imagenet50','clean')]:
        app.selectbox(key='cm_bank').set_value(b).run()
        app.selectbox(key='cm_case').set_value(c).run()
        assert not app.exception,app.exception
        for r in ['originals','calibrated','published']:
            app.selectbox(key='direction_ref_cm').set_value(r).run()
            assert not app.exception and len(app.get('plotly_chart'))==2
            for i,frame in enumerate([n,q]):
                g=frame[frame.bank.eq(b)&frame.condition.eq(c)&frame[r].notna()].sort_values('budget')
                for m in p.ARMS:
                    figure(app,p.NAMES[m],g[m]-g[r],i)
        app.radio(key='cm_scope').set_value(p.ev.study.NAMES[b]).run()
        assert app.dataframe[-1].value.Pairs.eq(14).all()
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and '### Calibrated margin' in app.markdown[-1].value
    print('Published U, 20 two-classifier comparisons, labels, plots and margin pseudocode passed')


if __name__=='__main__':
    check()
