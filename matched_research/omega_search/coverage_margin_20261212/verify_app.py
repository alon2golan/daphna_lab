"""Check that the individual data points and paper comparisons are visible in the dashboard."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

LIB=Path(__file__).resolve().parent.parent
ROOT=LIB.parents[1]
sys.path.insert(0,str(ROOT))
from vast_herding_dashboard_20261120 import recent_acquisitions as recent


def verify(study):
    source=(f'import sys;sys.path.insert(0,{str(ROOT)!r})\n'
            'from pathlib import Path\nfrom vast_herding_dashboard_20261120.recent_acquisitions import render\n'
            f'render(Path({str(LIB)!r}),str)')
    a=AppTest.from_string(source,default_timeout=30).run()
    a.selectbox(key='cov_recent_study').set_value(study).run()
    assert not a.exception,a.exception
    name=recent.STUDIES[study][0]
    rows=pd.read_csv(LIB/name/'paired.csv')
    tests=0
    for (bank,candidate),table in rows[rows.condition.eq('clean')].groupby(['bank','candidate']):
        a.selectbox(key='cov_recent_bank').set_value(bank).run()
        a.selectbox(key='cov_recent_method_'+name).set_value(candidate).run()
        a.selectbox(key='cov_recent_reference_'+name).set_value('best_three').run()
        assert not a.exception,a.exception
        assert a.selectbox(key='cov_recent_condition').value=='clean'
        for block,metric in zip(a.dataframe,[k for k in ['mlp','one_nn'] if k in table.metric.unique()]):
            d=table[(table.metric==metric)&(table.reference=='best_three')].sort_values('budget')
            np.testing.assert_array_equal(block.value['Labeled images'],d.budget)
            for key,col in [('delta_pp','Gain (pp)'),('candidate_accuracy','Candidate (%)'),('reference_accuracy','Reference (%)')]:
                np.testing.assert_allclose(block.value[col],d[key].round(2),atol=.00001)
        assert len(a.dataframe)==table.metric.nunique()
        tests+=1
    a.radio(key='cov_recent_output').set_value('Figures').run()
    assert not a.exception and len(a.get('vega_lite_chart'))==table.metric.nunique()
    a.segmented_control(key='cov_recent_view').set_value('Pseudocode').run()
    assert not a.exception and any('100' in m.value for m in a.markdown)
    print('Verified',study,tests,'clean trajectories and both display modes')


for study in ['Prototype regret in acquisition','Adjusted margin across selectors',
              'Changing only the first 100 images','One weight across both kernels']:
    if recent.files(LIB,study):
        verify(study)
