"""Check the actual widgets and paired curves against every measured budget."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120.dec13_comparison import STYLE


def test_tab():
    data=pd.read_csv(HERE/"dec13_scores.csv")
    app=AppTest.from_file(str(HERE/"dec13_tab.py"),default_timeout=15).run()
    assert not app.exception and len(app.get("plotly_chart"))==2
    app.radio(key="four_display").set_value("Scoreboard").run()
    app.segmented_control(key="four_view").set_value("Accuracy vs. MaxHerding").run()
    for (mode,bank,case),group in data.groupby(["mode","bank","condition"]):
        dataset="ImageNet50" if bank=="imagenet50" else "CIFAR-100"
        if app.selectbox(key="four_dataset").value!=dataset:
            app.selectbox(key="four_dataset").set_value(dataset).run()
        app.toggle(key="four_tuned").set_value(mode=="exploratory")
        app.selectbox(key="four_bank_"+dataset).set_value(bank)
        app.selectbox(key="four_case_"+dataset).set_value(case).run()
        assert not app.exception and len(app.dataframe)==2
        for chart,col in zip(app.dataframe,["mlp","one_nn"]):
            table=chart.value
            assert table.MaxHerding.eq(0).all()
            ref=group[group.method=="maxherding"].set_index("budget")[col]
            for method,rows in group.groupby("method"):
                values=rows.set_index("budget")[col]
                if values.notna().any():
                    np.testing.assert_allclose(table[STYLE[method][0]],(values-ref).round(6).round(2),atol=1e-5)
    app.multiselect(key="four_methods").set_value(["maxherding","joint_pc"]).run()
    app.selectbox(key="four_case_CIFAR-100").set_value("clean").run()
    assert app.multiselect(key="four_methods").value==["maxherding","joint_pc"]
    app.segmented_control(key="four_view").set_value("Pseudocode").run()
    assert not app.exception and any("Two-mask NPC" in t.value for t in app.markdown)


if __name__=="__main__":
    test_tab()
    print("All dashboard checks passed")
