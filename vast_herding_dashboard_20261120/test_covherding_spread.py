from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import covherding_followup as f
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def test():
    scores=f.spread_results()
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=35).run()
    app.segmented_control(key='cova_study').set_value('Matched radii').run()
    assert not app.exception
    assert len(app.get('plotly_chart'))==2
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for label,bank in f.BANKS.items():
        app.selectbox(key='cova_sp_bank').select(label).run()
        assert not app.exception
        assert len(app.get('plotly_chart'))==2
        cpu,nn=[json.loads(plot.proto.spec) for plot in app.get('plotly_chart')]
        assert len(cpu['data'])==2 and cpu['data'][1]['x']==f.HORIZON
        chart=nn['data']
        assert len(chart)==6+int(bank=='byol') and chart[-1]['x']==f.cov.BUDGETS
        data=scores[scores.condition.eq('clean')&scores.bank.eq(bank)].sort_values('budget')
        np.testing.assert_allclose(numbers(chart[-1]['y']),data.spread-data.plain,atol=1e-6)
        assert chart[-1]['legendgroup']=='Shared votes'
        assert len(app.dataframe[0].value)==len(f.SHARED) and len(app.dataframe[1].value)==3
        assert app.dataframe[0].value.iloc[0,4].startswith('3/14' if bank=='byol' else '13/14')
        for c,part in scores[scores.bank.eq(bank)].groupby('condition'):
            table=f.spread_table(part[part.budget.le(1400)])
            assert len(table)==len(f.SHARED)-2*int(c.startswith(('sym','asym')))
    app.multiselect(key='cova_sp_vars').set_value(['spread','walk','remaining']).run()
    app.selectbox(key='cova_sp_case').set_value('sym30').run()
    assert not app.exception and len(app.get('plotly_chart'))==1 and len(app.dataframe[0].value)==len(f.SHARED)-2
    print('Verified tuned radii, CPU pairs, complete original-grid scores and both 1NN comparison tables.')

if __name__=='__main__':test()
