"""Check separation, conditioning, reference subtraction, budget gaps and pilot-only methods."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import coverherding_ablation as a
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def test():
    draws = pd.read_csv(a.cov.STUDY/"discount.csv")
    table = a.repeat_overview(draws)
    assert table["Best of three"].tolist()==["51/56 (+4.00)", "51/56 (+2.25)", "50/56 (+4.25)"]
    assert a.repeat_overview(draws[draws.condition!="sym30"]).empty
    assert a.repeat_overview(pd.concat([draws,draws])).empty
    app = AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=30).run()
    assert not app.exception and app.title[0].value=="coverherding ablation"
    assert app.selectbox(key="cova_case").value=="clean"
    assert set(a.WEIGHTS).isdisjoint(a.cov.NAMES)
    assert len(app.get("plotly_chart"))>=1
    app.segmented_control(key="cova_view").set_value("Accuracy vs. reference").run()
    keys = ["probcover","pc_votes","pc_local_gap"]
    app.multiselect(key="cova_methods3").set_value(keys).run()
    for label,bank in a.BANKS.items():
        app.selectbox(key="cova_bank").select(label).run()
        app.selectbox(key="cova_case").select('sym40').run()
        assert not app.exception and app.multiselect[0].value==keys
        panels=app.get("plotly_chart")
        assert panels[-1].proto.id.endswith('ch_locked_draws')
        fig=json.loads(panels[-2].proto.spec)
        chosen=a.results(bank)
        frame=chosen[chosen.condition.eq("sym40")].pivot(index="budget",columns="method",values="one_nn")
        for trace,key in zip(fig["data"],keys,strict=True):
            assert trace["x"] == a.cov.BUDGETS and trace["legendgroup"]==a.LABELS[key]
            np.testing.assert_allclose(numbers(trace["y"]),(frame[key]-frame["probcover"]).round(10))
        table=a.paired_panel(bank,'one_nn')
        assert len(table[table.Regime.eq("Symmetric 20–50%")])>=4
        assert "CIFAR-100N · human" not in table.Regime.values or bank!="imagenet50"
    group='Predicted change'
    app.selectbox(key='cova_group').select(group).run()
    expected=['probcover','maxherding','uherding','npc',*a.GROUPS[group]]
    assert not app.exception and app.multiselect(key='cova_methods3').value==expected
    app.selectbox(key='cova_case').select('clean').run()
    assert not app.exception and app.multiselect(key='cova_methods3').value==expected
    fig=json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert [line['legendgroup'] for line in fig['data']]==[a.LABELS[m] for m in expected]
    app.selectbox(key='cova_group').select('1NN changes · MaxHerding').run()
    assert not app.exception
    assert set(app.multiselect(key='cova_methods3').value)==set(a.cov.REFERENCES)|set(a.GROUPS['1NN changes · MaxHerding'])
    check=table[table.Weight.eq('MaxHerding · 1NN changes')]
    assert 'Symmetric 40%' in check.Regime.values and 'Symmetric 20–50%' not in check.Regime.values
    app.selectbox(key='cova_case').select('sym40').run()
    app.multiselect(key="cova_methods3").set_value(["pc_anchor"]).run()
    assert not app.exception and app.info
    app.segmented_control(key="cova_view").set_value("Pseudocode").run()
    assert not app.exception and not app.get("plotly_chart")
    assert all(name in app.markdown[-1].value for name in a.WEIGHTS.values())
    print("Verified separate ablation page, 3 banks, controls, unavailable pairs, formulas and relative scores.")


if __name__ == '__main__':
    test()
