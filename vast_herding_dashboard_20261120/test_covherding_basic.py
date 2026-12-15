"""Streamlit smoke tests for the preserved ProbCover group in the CovHerding archive."""
from streamlit.testing.v1 import AppTest


def test_basic_group():
    app = AppTest.from_string(
        'from vast_herding_dashboard_20261120.covherding_archive import page\npage()',
        default_timeout=30)
    app.session_state["cov_group"] = "ProbCover"
    app.run()
    assert not app.exception
    assert len(app.multiselect)==1
    assert app.multiselect[0].options == [
        "ProbCover","ProbCover + ProbCover","MaxHerding","MaxHerding + ProbCover"]
    assert len(app.get("plotly_chart")) == 2 and not app.expander
    assert len(app.dataframe)==1 and len(app.dataframe[0].value)==20
    for bank in app.selectbox(key="cov_basic_bank").options:
        app.selectbox(key="cov_basic_bank").select(bank).run()
        assert not app.exception and len(app.get("plotly_chart"))==2
    if any(e.key=="cov_basic_radius" for e in app.radio):
        app.radio(key="cov_basic_radius").set_value("0.65").run()
        assert not app.exception and len(app.get("plotly_chart"))==2
    app.segmented_control(key="cov_view").set_value("Accuracy vs. reference").run()
    assert not app.exception and app.selectbox[-1].value == "ProbCover"
    app.segmented_control(key="cov_view").set_value("Pseudocode").run()
    assert not app.exception and len(app.markdown)==1 and not app.expander
    assert "H_j" in app.markdown[0].value and "bootstrap" not in app.markdown[0].value
    app.radio(key="cov_group").set_value("Original comparisons").run()
    assert not app.exception
    app.segmented_control(key="cov_view").set_value("Accuracy").run()
    assert not app.exception
    app.radio(key="cov_group").set_value("MaxHerding").run()
    assert not app.exception


if __name__ == "__main__":
    test_basic_group()
