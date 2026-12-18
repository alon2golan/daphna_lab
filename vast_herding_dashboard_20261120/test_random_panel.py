"""Random covers every bank/condition, with independent paired checks against the ablations."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import classifier_comparison as app, random_panel as rp
from vast_herding_dashboard_20261120.classifier_sync import PAIRS


def check():
    measured=app.measurements()
    bundle=np.load(HERE/'neighbour_extended.npz')
    paired=0
    curves=0
    for (bank,case),data in measured.groupby(['bank','condition']):
        r=app.random_scores(data)
        assert r.budget.tolist()==(app.random25.GRID if (bank,case) in rp.SPECIAL else app.BUDGETS)
        assert r[rp.METRICS].notna().all().all()
        assert r.test_count.eq(2500 if bank=='imagenet50' else 10000).all()
        assert app.plot(r,rp.METRICS).layout.xaxis.tickvals[-1]==r.budget.max()
        curves+=len(r)
        if case.startswith('asym'):continue
        j=['clean','sym20','sym30','sym40','sym50','cifar100n'].index(case)
        for metric,key in [('local','k13_a0.25'),('global','k0_a0.25')]:
            idx=bundle['keys'].tolist().index(key)
            original=bundle[bank+'0'][idx,0,j,:,1].astype(float)
            diff=np.abs(original-r[metric].to_numpy()[:36]*r.test_count.iat[0]/100)
            assert diff.max()<=2.001,(bank,case,metric,diff.max())
            paired+=len(diff)
    assert curves==1074
    bad=rp.panel().iloc[0].to_dict()
    bad['membership_key']='wrong'
    try:rp.combine(dict(itai=[bad],mlp=[],supervised=[]))
    except ValueError:pass
    else:raise AssertionError('Invalid membership accepted')
    t=AppTest.from_file(str(HERE/'classifier_tab.py'),default_timeout=30).run()
    t.selectbox(key='heads_dataset').select('ImageNet50').run()
    t.segmented_control(key='heads_acquisition_v2').set_value('random').run()
    assert not t.exception and len(t.selectbox(key='heads_random_budget').options)==36
    t.selectbox(key='heads_condition').select('asym50').run()
    assert not t.exception and len(t.get('plotly_chart'))==1
    t.segmented_control(key='heads_acquisition_v2').set_value('npc').run()
    assert not t.exception and any('1,600' in c.value for c in t.caption)
    print(curves,'random checkpoints,',paired,'independent count checks, and ImageNet50 controls verified')


if __name__=='__main__':check()
