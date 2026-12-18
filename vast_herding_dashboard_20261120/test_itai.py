"""Propagation points need matched labels. The global comparison instead pairs budgets."""
import sys, json
from pathlib import Path
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import classifier_comparison as app
from vast_herding_dashboard_20261120.classifier_sync import pair_scores, ITAI

def check():
    rows=app.measurements()
    assert not rows.duplicated(["bank","method","condition","budget"]).any()
    clean=rows[(rows.bank=='byol')&(rows.condition=='clean')]
    rand=app.random_scores(clean)
    both=pd.concat([clean,rand],ignore_index=True)
    signed=pd.read_csv(ITAI)
    raw=signed[(signed.condition=='clean') & (signed.bank=='byol')]
    assert set(raw.method)==set(app.ACQUISITIONS)
    for method in app.ACQUISITIONS:
        g=both[both.method==method]
        k=raw[(raw.method==method)&raw.budget.isin(g.budget)].sort_values('budget')
        np.testing.assert_allclose(g[g.budget<=10000].itai.dropna(),k.itai)
        fig=app.plot(g,['itai','global'])
        assert fig.data[0].name==app.HEADS['itai']
        assert list(fig.data[0].x)==list(g.dropna(subset=["itai"]).budget)
        diff=app.plot(g,['itai','global'],'itai')
        np.testing.assert_array_equal(diff.data[0].y,0)
        np.testing.assert_allclose(diff.data[1].y,(g['global']-g.itai).dropna().round(6))
    bad=raw.copy()
    bad.loc[bad.index[0],"membership_key"]="mismatched"
    try:pair_scores(both.drop(columns=['itai','itai_rounds','itai_admitted','itai_epoch']),bad)
    except ValueError:pass
    else:raise AssertionError('Rejected label sets should never appear')
    wide=app.global_scores(both)
    for m in app.ACQUISITIONS:
        known=both.loc[both.method.eq(m)].set_index('budget')['global']
        np.testing.assert_allclose(wide.set_index('budget').loc[known.index,m],known)
    ranks=app.global_scorecard(wide,list(app.ACQUISITIONS),'maxherding')
    for _,row in ranks.iterrows():
        m=next(k for k,v in app.ACQUISITIONS.items() if v==row['Acquisition'])
        gap=(wide[m]-wide.maxherding).dropna().round(6)
        assert row.Wins==f'{(gap>0).sum()}/{len(gap)}'
        assert np.isclose(row['Mean gain (pp)'],np.round(gap.mean(),2))
    t=AppTest.from_file(str(HERE/'classifier_tab.py'),default_timeout=35).run()
    toggle='heads_acquisition_v2'
    assert not t.exception and 'itai' in t.multiselect[0].value
    assert not any('All four' in x for x in t.segmented_control(key=toggle).options)
    for method in app.ACQUISITIONS:
        t.segmented_control(key=toggle).set_value(method).run()
        assert not t.exception and 'itai' in t.multiselect[0].value
        assert len(t.get('plotly_chart'))==1
    t.segmented_control(key=toggle).set_value(app.COMPARE).run()
    assert not t.exception and set(t.multiselect[0].value)==set(app.ACQUISITIONS)
    assert len(t.get('plotly_chart'))==1 and t.selectbox(key='heads_global_reference').value=='maxherding'
    t.segmented_control(key='heads_view').set_value('Accuracy vs. reference').run()
    t.selectbox(key='heads_global_reference').select('npc').run()
    t.selectbox(key='heads_condition').select('cifar100n').run()
    assert not t.exception and set(t.multiselect[0].value)==set(app.ACQUISITIONS)
    t.selectbox(key='heads_dataset').select('ImageNet50').run()
    t.selectbox(key='heads_condition').select('asym50').run()
    assert not t.exception and set(t.multiselect[0].value)==set(app.ACQUISITIONS)
    t.segmented_control(key='heads_view').set_value('Pseudocode').run()
    assert 'protected VAST' in t.markdown[-1].value
    print('Verified label-set identities, per-acquisition curves, relative scores and Global-only comparisons.')
if __name__=='__main__': check()
