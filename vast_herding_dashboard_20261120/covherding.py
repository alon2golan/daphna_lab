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
NEW_ARMS = {
    "released_additive": "Released additive (1+u)",
    "released_inner": "Released uncertainty-weighted neighbors",
    "released_outer": "Released uncertainty-weighted center",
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
        parts.append(df[df.method.isin(methods) & df.budget.between(100, 2000)])
    data = pd.concat(parts, ignore_index=True)
    keys = ["condition", "budget", "seed"]
    groups = data.groupby(keys)
    if (len(groups) != 200 or not groups.method.nunique().eq(len(ARMS)).all()
            or not groups.annotation_sha256.nunique().eq(1).all()
            or data.duplicated(keys + ["method"]).any() or data[["mlp", "one_nn"]].isna().any().any()):
        raise ValueError("Incomplete or mismatched CovHerding comparisons")
    paired = data[data.method.eq("released_uherding_byol")][keys + ["annotation_sha256"]]
    for method in NEW_ARMS:
        path = ui.DATA / "adaptive_coverage/released_uncertainty" / method / "accuracy.csv"
        if path.is_file():
            new = pd.read_csv(path)
            if (not new.method.eq(method).all() or new.duplicated(keys).any()
                    or new[["mlp", "one_nn"]].isna().any().any()
                    or len(new.merge(paired, validate="one_to_one")) != len(new)):
                raise ValueError(f"Unpaired released checkpoints for {method}")
            data = pd.concat([data, new], ignore_index=True)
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
    names = {**ARMS, **NEW_ARMS}
    pending = [name for method, name in NEW_ARMS.items() if method not in set(data.method)]
    if pending:
        st.caption("Awaiting verified results · " + " · ".join(pending))
    for index, name in enumerate(names.values()):
        ui.METHOD_STYLES.setdefault(name, (ui.COLORS[index % len(ui.COLORS)], ("solid", "dash")[index % 2],
                                            ("circle", "diamond", "square")[index % 3]))
    family = st.radio("Selector", ["Full pool", "Released", "Both"], index=2, horizontal=True, key="cov_family")
    if family != "Both":
        data = data[data.method.str.startswith("released_").eq(family == "Released")].copy()
    default_ref = "released_uherding_byol" if family == "Released" else "maxherding"
    data["method"] = data.method.map(names)
    st.caption("Original BYOL pool · 100–2,000 purchased labels · 20 budgets per condition. Compare within the same selector to isolate the weight.")
    ui.show_comparison(data, {"mlp": "MLP", "one_nn": "Cosine 1NN"}, view,
                       ARMS[default_ref], "cov", baseline_methods=[ARMS[k] for k in controls],
                       reference_choices=list(names.values()), fit_budget_axis=True, stacked=True)
