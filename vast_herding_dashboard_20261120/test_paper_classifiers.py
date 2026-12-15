from pathlib import Path
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import paper_classifiers as app


def test_data():
    d = app.measurements()
    assert len(d[d.budget<=2000]) == 2315 and d.seed.eq(0).all() and d.draw.eq(0).all()
    assert d.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert d.groupby(['bank','condition','method']).ngroups == 116
    assert d[[k for k in app.HEADS if k != "mlp"]].apply(lambda col: col.between(0,100)).all().all()
    assert d[d.budget<=2000].mlp.between(0,100).all() and d.mlp.dropna().between(0,100).all()
    table = app.overview(d)
    assert len(table) == 32
    mlp = table[(table.Dataset=='All') & (table.Reference=='MLP')].iloc[0]
    assert mlp["Local wins"] == f"{(d.local>d.mlp).sum()}/{d.mlp.count()}"
    best = d.local - d[app.PUBLISHED].max(axis=1)
    assert table.iloc[0]["Local wins"] == f"{best.gt(0).sum()}/{len(d)}"
    assert table.iloc[0]["Local gain (pp)"] == round(best.mean(), 2)
    assert (d.fitted_count.gt(0) & d.fitted_count.le(d.budget)).all()
    pc = d[d.method.eq('probcover')]
    assert pc.radius.eq(pc.bank.map({'byol':.65,'simclr':.65,'imagenet50':.85})).all()
    for (bank, case, method), block in d.groupby(['bank','condition','method']):
        end = 1500 if (bank,case,method)==('imagenet50','asym50','npc') else 2000
        assert block[block.budget<=2000].budget.tolist()==list(range(100,end+1,100))
        n=len(block[block.budget>2000])
        assert block[block.budget>2000].budget.tolist()==list(range(2500,10001,500))[:n]
        if method!='npc':
            assert block.fitted_count.eq(block.budget).all()
        scores = app.summary(block,app.REFERENCES)
        for i, ref in enumerate(app.REFERENCES):
            gap = (block.local - block[ref]).dropna().round(6)
            assert abs(scores.iloc[i]['Local (%)']-block.loc[gap.index,'local'].mean()) <= .005001
            assert scores.iloc[i]['Local wins']==f"{(gap>0).sum()}/{len(gap)}"
            assert abs(scores.iloc[i]['Local gain (pp)']-gap.mean()) <= .005001
        if case=='clean':
            for ref in [None,*app.HEADS]:
                fig = app.plot(block,list(app.HEADS),ref)
                for key,line in zip(app.HEADS,fig.data,strict=True):
                    expected = block[key] if ref is None else (block[key]-block[ref]).round(6)
                    np.testing.assert_array_equal(line.y,expected)
                    np.testing.assert_array_equal(line.x,block.budget)
                    assert line.hovertemplate.startswith(app.HEADS[key]+" · ")
                    assert line.line.dash=='solid'


def test_page():
    a = AppTest.from_file(str(HERE/'paper_classifiers_tab.py'),default_timeout=25).run()
    assert not a.exception and a.selectbox(key='pcmp_noise').value=='clean'
    assert len(a.get('plotly_chart'))==4
    assert {'one_nn','mlp'} <= set(a.multiselect(key='pcmp_selected').value)
    a.selectbox(key='pcmp_bank').select('simclr').run()
    a.selectbox(key='pcmp_noise').select('cifar100n').run()
    a.segmented_control(key='pcmp_view').set_value('Accuracy vs. reference').run()
    assert not a.exception and a.selectbox(key='pcmp_reference').value=='simpleshot'
    for key in ['cnaps','one_nn','mlp']:
        a.selectbox(key='pcmp_reference').select(key).run()
        assert not a.exception and len(a.get('plotly_chart'))==4
    a.selectbox(key='pcmp_dataset').select('ImageNet50').run()
    assert not a.exception and 'CIFAR-100N · human' not in a.selectbox(key='pcmp_noise').options
    a.selectbox(key='pcmp_noise').select('asym50').run()
    a.segmented_control(key='pcmp_acquisition').set_value('npc').run()
    assert not a.exception and a.selectbox(key='pcmp_budget').value==1500
    assert len(a.get('plotly_chart'))==1
    a.segmented_control(key='pcmp_view').set_value('Pseudocode').run()
    assert not a.exception and 'Simple CNAPS' in a.markdown[-1].value
    assert r'D_{ab}=\frac1N' in a.markdown[-1].value


if __name__=='__main__':
    test_data()
    test_page()
    print('All grid, chart, scorecard and navigation checks passed.')
