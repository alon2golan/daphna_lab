from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import omega_study as ui


# Names are local to this page so existing legends retain their original wording.
ARMS = {
    "released_uherding_support": "Uncovered-neighbor U-Herding",
    "uncovered_support": "Uncovered-neighbor MaxHerding",
    "inner_bootstrap_support": "Uncertainty-weighted neighbors",
    "outer_bootstrap_support": "Uncertainty-weighted center",
    "released_uherding_byol": "Released U-Herding",
    "maxherding": "MaxHerding",
    "released_uherding_unit": "Released U-Herding · matched unit",
    "bootstrap": "Additive MaxHerding (1+u)",
}
FILES = {
    "results/accuracy.csv": ["maxherding", "bootstrap"],
    "adaptive_coverage/support/accuracy.csv": ["uncovered_support"],
    "adaptive_coverage/uncertain_uncovered/accuracy.csv": ["inner_bootstrap_support", "outer_bootstrap_support"],
    "adaptive_coverage/published_uherding/accuracy.csv": ["released_uherding_byol"],
    "adaptive_coverage/published_uherding/weight_only/accuracy.csv": ["released_uherding_unit", "released_uherding_support"],
}


def measurements():
    parts = []
    for path, methods in FILES.items():
        df = pd.read_csv(ui.DATA / path)
        parts.append(df[df.method.isin(methods) & df.budget.between(400, 2000)])
    data = pd.concat(parts, ignore_index=True)
    keys = ["condition", "budget", "seed"]
    groups = data.groupby(keys)
    if (len(groups) != 170 or not groups.method.nunique().eq(len(ARMS)).all()
            or not groups.annotation_sha256.nunique().eq(1).all()
            or data.duplicated(keys + ["method"]).any() or data[["mlp", "one_nn"]].isna().any().any()):
        raise ValueError("Incomplete or mismatched CovHerding comparisons")
    return data


def page():
    st.title("CovHerding")
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy", key="cov_view") or "Accuracy"
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("COVHERDING.md").read_text())
        return
    data = measurements()
    controls = ["maxherding", "released_uherding_byol", "released_uherding_unit", "bootstrap"]
    for index, name in enumerate(ARMS.values()):
        ui.METHOD_STYLES.setdefault(name, (ui.COLORS[index % len(ui.COLORS)], ("solid", "dash")[index % 2],
                                            ("circle", "diamond", "square")[index % 3]))
    data["method"] = data.method.map(ARMS)
    st.caption("Original BYOL pool · 400–2,000 purchased labels · 17 budgets per condition. Compare within the same selector to isolate the weight.")
    ui.show_comparison(data, {"mlp": "Neural classifier", "one_nn": "Cosine 1NN"}, view,
                       ARMS["maxherding"], "cov", baseline_methods=[ARMS[k] for k in controls],
                       reference_choices=list(ARMS.values()))
