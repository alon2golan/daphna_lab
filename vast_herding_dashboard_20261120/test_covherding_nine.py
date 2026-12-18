"""Verify the focused page, both ImageNet50 graphs, and the original archive."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import covherding as cov


def test_results():
    assert len(cov.NAMES) == len(set(cov.NAMES.values())) == 13
    assert len(cov.VARIANTS) == 9 and len(cov.REFERENCES) == 4
    assert len(cov.FAMILIES) == 3 and all(len(ids) == 3 for ids in cov.FAMILIES.values())
    original = cov.ui.DATA / "adaptive_coverage/split_20261208/exports"
    actual = 0
    for bank in cov.BANKS.values():
        data = cov.encoder_results(bank)
        expected = pd.read_csv(original / bank / "accuracy.csv")
        expected = expected[expected.method.isin(cov.NAMES) & expected.method.ne("npc")].sort_values(["condition", "budget", "method"])
        pd.testing.assert_frame_equal(data[data.method.ne("npc")][expected.columns].reset_index(drop=True),
                                      expected.reset_index(drop=True))
        native = pd.read_csv(cov.ui.DATA / "classifier_grid_20261212/npc/accuracy.csv")
        native = native[native.bank.eq(bank)].sort_values(["condition","budget"])
        pd.testing.assert_frame_equal(data[data.method.eq("npc")].reset_index(drop=True),
                                      native[data.columns].reset_index(drop=True), check_dtype=False)
        pub = cov.encoder_results(bank, released=True)
        assert len(pub[pub.method.eq("uherding")]) == len(cov.released_scores(bank))
        actual += data.method.isin(cov.VARIANTS).sum()
        for field in cov.METRICS.values():
            for case in ["clean","asym50"]:
                side = cov.against_references(data,case,field,list(cov.NAMES))
                assert side.shape == (9,6)
                tab = data[data.condition.eq(case)].pivot(index="budget",columns="method",values=field).dropna()
                assert len(tab) == (15 if bank=="imagenet50" and case=="asym50" else 20)
                best = tab[list(cov.REFERENCES)].max(axis=1)
                for j, method in enumerate(cov.VARIANTS):
                    dif = (tab[method]-best).round(6)
                    assert side.at[j,"Best of four"] == f"{(dif>0).sum()}/{len(dif)} ({dif.mean():+.2f})"
                assert cov.against_references(data,case,field,["npc"]).empty
            first = next(iter(cov.NAMES))
            scores = cov.scorecard(data, list(cov.NAMES), first, field)
            assert len(scores) == data.condition.nunique() * 12
            assert (scores.Wins + scores.Ties + scores.Losses).eq(scores.Pairs).all()
            assert set(scores.Method) == set(cov.NAMES.values()) - {cov.NAMES[first]}
    original = cov.encoder_results("imagenet50")
    current = cov.encoder_results("imagenet50", 0.85)
    rerun = pd.read_csv(cov.ui.DATA / "cov085_20261215/accuracy.csv")
    for key in cov.VARIANTS:
        a = current[current.method.eq(key)].drop(columns=["npc_linear","fitted_count"]).reset_index(drop=True)
        fixed = key.startswith("gaussian_")
        source = original if fixed else rerun
        b = source[source.method.eq(key)].sort_values(["condition", "budget"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b[a.columns])
        if not fixed:
            actual += len(a)
    assert actual == 9900


def numbers(values):
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return values


def check_plots(app, count):
    assert not app.exception and len(app.multiselect) == 1
    assert app.multiselect[0].options == list(cov.NAMES.values())
    assert len(app.get("plotly_chart")) == 2
    for plot in app.get("plotly_chart"):
        spec = json.loads(plot.proto.spec)
        assert len(spec["data"]) == count
        assert set(x["legendgroup"] for x in spec["data"]) <= set(cov.NAMES.values())
        assert all(x["x"] == cov.BUDGETS and x["line"]["dash"] == "solid" for x in spec["data"])
        assert spec["layout"]["xaxis"]["tickvals"] == cov.BUDGETS[1::2]


def test_interface():
    app = AppTest.from_string(
        'from vast_herding_dashboard_20261120.covherding import page\npage()', default_timeout=35).run()
    check_plots(app, 13)
    assert len(app.expander)==1 and app.selectbox(key="cov9_noise").value == "clean"
    for bank in cov.BANKS:
        app.selectbox(key="cov9_bank").select(bank).run()
        check_plots(app, 13)
    assert app.radio(key="cov9_radius").value == .85
    assert "CIFAR-100N · human" not in app.selectbox(key="cov9_noise").options
    app.radio(key="cov9_radius").set_value(.65).run()
    app.segmented_control(key="cov9_view").set_value("Accuracy vs. reference").run()
    check_plots(app, 13)
    keys = ["uncovered_support", "gaussian_outer_bootstrap"]
    app.multiselect(key="cov13_methods").set_value(keys).run()
    app.selectbox(key="cov9_ref").select(keys[1]).run()
    app.selectbox(key="cov9_noise").select("sym50").run()
    check_plots(app, 2)
    assert app.multiselect[0].value == keys
    assert app.selectbox(key="cov9_ref").options == [cov.NAMES[k] for k in keys]
    scores = cov.encoder_results("imagenet50").query('condition=="sym50"')
    for fig, field in zip(app.get("plotly_chart"), cov.METRICS.values()):
        table = scores.pivot(index="budget", columns="method", values=field)
        traces = json.loads(fig.proto.spec)["data"]
        np.testing.assert_allclose(numbers(traces[0]["y"]), (table[keys[0]] - table[keys[1]]).round(10))
        np.testing.assert_allclose(numbers(traces[1]["y"]), 0)
    app.segmented_control(key="cov9_view").set_value("Pseudocode").run()
    assert not app.exception and not app.expander and not app.get("plotly_chart")
    text = app.markdown[-1].value
    # Multiline display math must use standalone delimiters. Otherwise the
    # Markdown parser can swallow all later text into one KaTeX expression.
    assert [line.strip() for line in text.splitlines() if "$$" in line] == ["$$"] * 8
    assert all(v in text for v in [*cov.FAMILIES, *cov.PLACEMENTS])
    assert all(v in text for v in cov.REFERENCES.values())
    assert not any(v in text for v in ["5-NN", "pilot", "density vote"])


def test_archive():
    app = AppTest.from_file(str(HERE / "dec12_tab.py"), default_timeout=50).run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    app.toggle(key="dec12_selection_only").set_value(True).run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    app.segmented_control(key="dec12_section").set_value("CovHerding archive").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    assert "Netta NPC" in app.multiselect[0].options
    for group in ["ProbCover", "MaxHerding", "Original comparisons"]:
        app.radio(key="cov_group").set_value(group).run()
        assert not app.exception and len(app.get("plotly_chart")) >= 2
        app.segmented_control(key="cov_view").set_value("Pseudocode").run()
        assert not app.exception and app.markdown
        app.segmented_control(key="cov_view").set_value("Accuracy").run()
    app.segmented_control(key="dec12_section").set_value("12.12 comparisons").run()
    assert not app.exception and len(app.get("plotly_chart")) == 1


if __name__ == "__main__":
    test_results()
    test_interface()
    test_archive()
    print("Verified 9,900 checkpoints, nine variants and four references, paired charts, filters and both archive sections.")
