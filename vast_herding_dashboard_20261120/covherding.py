from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import omega_study as ui


# Names are local to this page so existing legends retain their original wording.
ARMS = {
    "uncovered_support": "Uncovered-neighbor MaxHerding",
    "inner_bootstrap_support": "Uncertainty-weighted neighbors",
    "outer_bootstrap_support": "Uncertainty-weighted center",
    "uherding": "U-Herding (full pool)",
    "maxherding": "MaxHerding",
    "probcover": "ProbCover",
}
STYLES = {
    ARMS["probcover"]: ("#CB402D", "solid", "triangle-down"),
    ARMS["uncovered_support"]: ("#0072B2", "solid", "circle"),
    ARMS["inner_bootstrap_support"]: ("#E69F00", "solid", "diamond"),
    ARMS["outer_bootstrap_support"]: ("#A33FA1", "solid", "triangle-up"),
    ARMS["uherding"]: ("#009E73", "solid", "cross"),
    ARMS["maxherding"]: ("#808080", "solid", "square"),
}
FILES = {
    "all_label/probcover_native.csv": ["probcover"],
    "results/accuracy.csv": ["maxherding", "uherding"],
    "adaptive_coverage/support/accuracy.csv": ["uncovered_support"],
    "adaptive_coverage/uncertain_uncovered/accuracy.csv": ["inner_bootstrap_support", "outer_bootstrap_support"],
}


def measurements():
    parts = []
    for path, methods in FILES.items():
        df = pd.read_csv(ui.DATA / path)
        parts.append(df[df.method.isin(methods) & df.budget.between(100, 2000)])
    data = pd.concat(parts, ignore_index=True)
    keys = ["condition", "budget", "seed"]
    groups = data.groupby(keys)
    if (len(groups) != 200 or not groups.method.nunique().eq(len(ARMS)).all()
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
    controls = ["maxherding", "uherding", "probcover"]
    data["method"] = data.method.map(ARMS)
    st.caption("Original BYOL pool · 100–2,000 labels · 20 budgets per condition. Herding bandwidth h=1 · ProbCover radius 0.65.")
    ui.show_comparison(data, {"mlp": "MLP", "one_nn": "Cosine 1NN"}, view,
                       ARMS["maxherding"], "cov", baseline_methods=[ARMS[k] for k in controls],
                       reference_choices=list(ARMS.values()), fit_budget_axis=True, stacked=True, solid_lines=True, styles=STYLES, default_condition="clean")
