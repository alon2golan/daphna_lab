"""Check all matched weight summaries, the additive breakdown and plotted values."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import mass_panel as panel
from vast_herding_dashboard_20261120.test_mass_panel import gains,figure


def check():
    root=panel.ev.ROOT
    frames=panel.weight_transfer()
    report=pd.read_csv(root/'split_transfer_summary.csv')
    assert set(frames)=={'mh','pc','shared'}
    for k,g in frames.items():
        gains(g,report[report.kernel.eq(k)])
    parts=pd.read_csv(root/'split_transfer_parts.csv')
    assert len(parts)==1160
    np.testing.assert_allclose(parts.total_pp,parts.kernel_pp+parts.weight_pp+parts.start_pp+parts.reference_pp,atol=5.e-7)
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90)
    app.query_params['study']='weight-transfer'
    app.run()
    assert not app.exception and len(app.dataframe)==2,app.exception
    assert len(app.dataframe[0].value)==18
    cols=['reference_pp','kernel_pp','weight_pp','start_pp','total_pp']
    for i,row in enumerate(app.dataframe[1].value.itertuples(index=False,name=None)):
        bank,method=row[:2]
        t=parts[(parts.bank.map(panel.ev.study.NAMES)==bank)&(parts.method.map(panel.NAMES)==method)
                &parts.budget.le(1400)&parts.condition.eq('clean')]
        assert len(t)==14
        np.testing.assert_allclose(row[2:],t[cols].mean().round(3).values,atol=.001)
    for k,b,c in [('shared','byol','clean'),('mh','imagenet50','sym40'),('pc','simclr','cifar100n')]:
        app.selectbox(key='wt_bank').select(b).run()
        app.selectbox(key='wt_kernel').select(k)
        app.selectbox(key='wt_case').select(c).run()
        assert not app.exception,app.exception
        g=frames[k]
        d=g[g.bank.eq(b)&g.condition.eq(c)].sort_values('budget')
        assert app.selectbox(key='direction_ref_weight_transfer_'+k).value==panel.PARENTS.get(k,'unit')
        for m in ['instantf','visual_prediction']:
            figure(app,panel.NAMES[m],d[m]-d.unit)
    app.segmented_control(key='cova_view').set_value('Accuracy').run()
    figure(app,panel.NAMES['visual_prediction'],d.visual_prediction)
    print('Matched weight summaries, ablation breakdown and clean, synthetic and human curves checked.')


if __name__=='__main__':check()
