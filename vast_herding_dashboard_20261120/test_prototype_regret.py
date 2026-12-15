"""Rebuild every plotted comparison from the per-seed rows and exercise the live controls."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import prototype_regret as pr


def test_pairs():
    raw = pd.read_csv(pr.DATA)
    assert all(pr.label(m) for m in raw.method.unique())
    n = 0
    for (bank, case), group in raw.groupby(["bank", "condition"]):
        for mode, seeds in pr.RUNS.items():
            if not set(seeds) <= set(group.seed):
                continue
            n += 1
            a = pr.aggregate(raw, bank, case, mode)
            source = group[group.seed.isin(seeds)]
            methods = list(a.method.unique())
            for metric in pr.METRICS:
                wide = source.pivot(index=["seed","budget"], columns="method", values=metric)
                base = wide[[k for k in pr.CORE if k in wide]].max(axis=1)
                best = base.groupby("budget").mean()
                abs_values = pr.matrix(a, metric, pr.VIEWS[0], methods)
                differences = pr.matrix(a, metric, pr.VIEWS[1], methods)
                gains = pr.matrix(a, metric, pr.VIEWS[2], methods)
                assert differences.maxherding.eq(0).all()
                for m in wide:
                    s = wide[m].groupby("budget")
                    valid = s.mean().where(s.count().eq(len(seeds)))
                    if not valid.notna().any():
                        assert m not in abs_values
                        continue
                    parent = source.loc[source.method.eq(m),"parent"].iloc[0]
                    for arr, expected in [(abs_values,valid), (differences,valid-wide.maxherding.groupby("budget").mean()),
                                          (gains,valid-wide[parent].groupby("budget").mean())]:
                        np.testing.assert_allclose(arr[m],expected,rtol=0,atol=1.e-6,equal_nan=True)
                np.testing.assert_allclose(a[metric+"_best"],a.budget.map(best))
    print(n, "combinations of bank, noise and run verified")


def test_page():
    app = AppTest.from_file(str(HERE/"prototype_regret_tab.py"),default_timeout=20).run()
    def charts():
        assert not app.exception and len(app.get("plotly_chart")) == 2
    charts()
    assert app.selectbox(key="pr_condition_byol").value=="clean"
    assert app.selectbox(key="pr_run_repeat").value=="pooled"
    table=app.dataframe[0].value.set_index("Method")
    assert table.loc[pr.label("cross_pc"),"vs parent"]=="13/14 (+0.73)"
    assert "regret_pc" not in app.multiselect(key="pr_methods").value
    app.selectbox(key="pr_run_repeat").set_value("fresh").run()
    assert "regret_pc" in app.multiselect(key="pr_methods").value
    chosen=["probcover","cross_pc","regret_pc"]
    app.multiselect(key="pr_methods").set_value(chosen).run()
    for case in pr.CASES:
        app.selectbox(key="pr_condition_byol").set_value(case).run()
        charts()
        assert set(app.multiselect(key="pr_methods").value)==set(chosen)&set(pr.aggregate(
            pd.read_csv(pr.DATA),"byol",case,"fresh" if case in ("clean","cifar100n") else "pilot").method)
    app.selectbox(key="pr_condition_byol").set_value("clean").run()
    assert set(app.multiselect(key="pr_methods").value)==set(chosen)
    for feature in ["simclr","barlow","moco","byol"]:
        app.selectbox(key="pr_bank_CIFAR-100").set_value(feature).run()
        charts()
    app.selectbox(key="pr_data").set_value("ImageNet50").run()
    charts()
    app.selectbox(key="pr_run_repeat").set_value("pooled").run()
    app.multiselect(key="pr_methods").set_value(["maxherding","regret_max","cross_max"]).run()
    app.segmented_control(key="pr_view").set_value(pr.VIEWS[1]).run()
    charts()
    t=app.dataframe[0].value.set_index("Method")
    assert t.loc[pr.label("regret_max"),"vs best of 4"]=="7/14 (-0.13)"
    assert app.dataframe[2].value.MaxHerding.eq(0).all()
    app.selectbox(key="pr_budget").set_value(400).run()
    assert list(app.dataframe[2].value.index)==[400]
    app.segmented_control(key="pr_view").set_value(pr.VIEWS[2]).run()
    charts()
    assert "maxherding" not in app.multiselect(key="pr_methods").value
    app.segmented_control(key="pr_view").set_value("Pseudocode").run()
    assert not app.exception and "0.377" in app.markdown[0].value
    app.segmented_control(key="pr_view").set_value("Accuracy").run()
    charts()
    assert "maxherding" in app.multiselect(key="pr_methods").value
    print("Page filters, saved choices, references, scorecard, ablation and pseudocode verified")


if __name__=="__main__":
    test_pairs()
    test_page()
