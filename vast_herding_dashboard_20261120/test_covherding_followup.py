"""Test the measured human CPU panel, NPC guards and sensitivity views."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import covherding_followup as f
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def bad(df,old=None):
    try:
        f.validate_pairs(df,old)
    except ValueError:
        return
    raise AssertionError("accepted invalid pair")


def test():
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=35).run()
    assert not app.exception
    assert 'pc_closer_every_vote' in app.multiselect(key='cova_methods3').value
    results=pd.read_csv(f.ROOT/'locked.csv')
    table=f.closer_summary(results)
    assert table.Symmetric.tolist()==['50/56 (+4.77)','52/56 (+2.51)','49/56 (+5.66)']
    assert table.Asymmetric.tolist()==['37/56 (+1.02)','40/56 (+0.62)','33/56 (+1.36)']
    try:
        f.closer_summary(pd.concat([results,results]))
    except ValueError:
        pass
    else:
        raise AssertionError('Repeated score panel incorrectly permitted')
    app.segmented_control(key='cova_study').set_value('CIFAR-100N · all references').run()
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for label,bank in list(f.BANKS.items())[:2]:
        app.selectbox(key='ch_hbank').select(label).run()
        assert not app.exception
        w=f.human_results(bank)
        for plot,field in zip(app.get('plotly_chart'),['cpu_mlp','one_nn'],strict=True):
            spec=json.loads(plot.proto.spec)
            matrix=w.pivot(index='budget',columns='method',values=field)
            assert len(spec['data'])==6
            for line,m in zip(spec['data'],f.HUMAN,strict=True):
                assert line['x']==f.HORIZON and line['legendgroup']==f.HUMAN[m]
                np.testing.assert_allclose(numbers(line['y']),matrix[m]-matrix['probcover'],atol=1e-6)
    app.segmented_control(key='cova_study').set_value('NPC · rejected centers').run()
    app.selectbox(key='cova_npcbank').select('ImageNet50 · BYOL').run()
    app.radio(key='cova_npcr').set_value(.85).run()
    assert not app.exception and len(app.dataframe)>=1
    # Artificial paired records for validation only. Never placed in the dashboard data.
    t=pd.read_csv(f.ROOT/'archive_native.csv')
    t=t[(t.bank=='byol')&(t.method=='probcover')&(t.condition=='sym20')&t.budget.le(1400)]
    first=t.assign(method='unit',radius=.65,npc_linear=50.,kept=1,selected_hash='c'*64,mask_hash='d'*64)
    both=pd.concat([first,first.assign(method='discount')])
    ok=f.validate_pairs(both)
    assert len(ok)==28
    bad(both.iloc[1:])
    bad(pd.concat([both,both]))
    bad(both.assign(radius=.85))
    bad(both.assign(annotation_sha256='a'*64))
    bad(both.assign(kept=0))
    bad(both.assign(mask_hash='b'*64),ok)
    bad(pd.concat([first,first.assign(method='discount',selected_hash='a'*64)]))
    print("Checked all CPU and 1NN human-label curves, both NPC radius choices and unmatched-record safeguards.")


if __name__=='__main__':test()
