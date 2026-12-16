"""Check acquisition-center endpoints against both full paired reports and chart arrays."""
from pathlib import Path
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import scarce_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure
from vast_herding_dashboard_20261120.test_mass_panel import gains,gains_for


def check():
    q,h=p.paired()
    for frame,metric in [(q,'one_nn'),(h,'cpu_mlp')]:
        for name in ['endpoint','temporal']:
            t=pd.read_csv(p.ev.ROOT/f'{name}_{metric}_summary.csv')
            gains(frame,t[t.reference.isin(frame.columns)])
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Uncertainty weights').run()
    app.radio(key='scarce_group').set_value('Center vs. target').run()
    assert not app.exception and len(app.get('plotly_chart'))==2
    for i,g in enumerate((h,q)):
        d=g[g.bank.eq('byol')&g.condition.eq('clean')].sort_values('budget')
        for m in [*p.ENDPOINT,'calibrated','dimension','published']:
            figure(app,p.NAMES[m],d[m],i)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','clean'),('byol','cifar100n'),('simclr','clean'),('simclr','cifar100n'),('imagenet50','clean')]:
        app.selectbox(key='scarce_bank').set_value(b).run()
        app.selectbox(key='scarce_case').set_value(c).run()
        assert not app.exception,app.exception
        assert len(app.dataframe[0].value)==(8 if c=='cifar100n' else 12)
        for ref in ['calibrated','originals','dimension']:
            app.selectbox(key='direction_ref_scarce').set_value(ref).run()
            for i,g in enumerate([h,q]):
                for m in p.ENDPOINT:
                    figure(app,p.NAMES[m],gains_for(g,b,c,m,ref),i)
    app.radio(key='scarce_group').set_value('Two consecutive rounds').run()
    assert not app.exception and len(app.dataframe)==3,app.exception
    for b,c in [('imagenet50','clean'),('byol','cifar100n'),('simclr','clean')]:
        app.selectbox(key='scarce_bank').set_value(b).run()
        app.selectbox(key='scarce_case').set_value(c).run()
        assert len(app.dataframe[-1].value)==(2 if c=='cifar100n' else 3)
        for ref in ['calibrated','originals','mean_unc']:
            app.selectbox(key='direction_ref_scarce').set_value(ref).run()
            for i,g in enumerate([h,q]):
                figure(app,p.NAMES['two_round'],gains_for(g,b,c,'two_round',ref),i)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and '#### Center vs. target' in app.markdown[-1].value
    assert '#### Two consecutive rounds' in app.markdown[-1].value
    print('Verified temporal and center uncertainty, both classifiers, paired references and all five settings')


if __name__=='__main__':
    check()
