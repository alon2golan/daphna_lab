"""Check data filtering, exact deltas, every tab and all pending-run denominators."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120.dec13_transfer import BANK, METHODS


def test_controls():
    d=pd.read_csv(HERE/"dec13_transfer.csv")
    app=AppTest.from_file(str(HERE/"dec13_tab.py"),default_timeout=20).run()
    app.segmented_control(key="four_view").set_value("Transfer").run()
    assert not app.exception and app.selectbox(key="transfer_family").value=="cross"
    assert app.selectbox(key="transfer_case").value=="clean"
    assert app.radio(key="transfer_ref").value=="parent_accuracy"
    for family in d.family.unique():
        app.selectbox(key="transfer_family").set_value(family).run()
        assert not app.exception
        for mode in d[d.family.eq(family)].study.unique():
            app.selectbox(key="transfer_study").set_value(mode).run()
            assert not app.exception
            choices=d[d.family.eq(family)&d.study.eq(mode)]
            for case,group in choices.groupby("condition"):
                app.selectbox(key="transfer_case").set_value(case).run()
                for ref in ("parent_accuracy","best_three","best_four","best_eight"):
                    if group[ref].notna().sum()==0:continue
                    app.radio(key="transfer_ref").set_value(ref).run()
                    assert not app.exception
                    table=app.dataframe[0].value
                    present=group[group[ref].notna()]
                    assert len(table)==present.groupby(["bank","parent"]).ngroups
                    assert len(app.get("plotly_chart"))==present.parent.nunique()
                    for (bank,parent),g in present.groupby(["bank","parent"]):
                        r=table[(table["Dataset and features"]==BANK[bank])&table.Parent.str.startswith(METHODS[parent])].iloc[0]
                        delta=(g.accuracy-g[ref]).round(6)
                        assert r.Wins==f"{delta.gt(0).sum()}/{len(g)}"
                        assert r.Ties==delta.eq(0).sum() and r.Losses==delta.lt(0).sum()
                        expected=np.sign(delta.mean())*np.floor(abs(delta.mean())*100+0.5000001)/100
                        np.testing.assert_allclose(r["Mean gain (pp)"],expected)
    app.segmented_control(key="four_view").set_value("Accuracy").run()
    assert not app.exception and len(app.get("plotly_chart"))==2


if __name__=="__main__":
    test_controls()
    print("Transfer controls, matched pairs, denominators and returns to Accuracy verified")
