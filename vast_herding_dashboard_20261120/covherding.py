"""The nine CovHerding variants share a batch protocol and two evaluation classifiers."""
from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import omega_study as ui


BANKS = {
    "CIFAR-100 · BYOL": "byol",
    "CIFAR-100 · SimCLR": "simclr",
    "CIFAR-100 · Barlow Twins": "barlow",
    "CIFAR-100 · MoCo v2+": "moco",
    "ImageNet50 · BYOL": "imagenet50",
}
FAMILIES = {
    "MaxHerding + ProbCover": ("uncovered_support", "inner_bootstrap_support", "outer_bootstrap_support"),
    "ProbCover + ProbCover": ("radius_count", "radius_inner_bootstrap", "radius_outer_bootstrap"),
    "MaxHerding + MaxHerding": ("gaussian_count", "gaussian_inner_bootstrap", "gaussian_outer_bootstrap"),
}
PLACEMENTS = ("Plain", "Uncertain neighbors", "Uncertain center")
NAMES = {key: f"{family} · {placement}" for family, ids in FAMILIES.items()
         for key, placement in zip(ids, PLACEMENTS)}
COLORS = ("#1572CD", "#00987D", "#AA44AC", "#D34632", "#CA8500",
          "#6546BA", "#62666E", "#8C5236", "#0089B1")
STYLES = {name: (color, "solid", ("circle", "diamond", "triangle-up")[i % 3])
          for i, (name, color) in enumerate(zip(NAMES.values(), COLORS))}
BUDGETS = list(range(100, 2001, 100))
SYNTHETIC = [f"{kind}{r}" for kind in ("sym", "asym") for r in (20, 30, 40, 50)]
METRICS = {"MLP": "mlp", "Cosine 1NN": "one_nn"}


def encoder_results(bank, radius=0.65):
    if bank not in BANKS.values() or radius not in ((0.65, 0.85) if bank == "imagenet50" else (0.65,)):
        raise ValueError("Unknown feature bank or radius")
    source = ui.DATA / "adaptive_coverage/split_20261208/exports" / bank / "accuracy.csv"
    original = pd.read_csv(source)
    data = original[original.method.isin(NAMES)].copy()
    if radius == 0.85:
        rerun = pd.read_csv(ui.DATA / "cov085_20261215/accuracy.csv")
        # Only the first two families use a radius. The Gaussian family is identical at both settings.
        fixed = FAMILIES["MaxHerding + MaxHerding"]
        data = pd.concat([rerun[rerun.method.isin(NAMES) & ~rerun.method.isin(fixed)],
                          data[data.method.isin(fixed)]], ignore_index=True)
    cases = ["clean", *SYNTHETIC] + ([] if bank == "imagenet50" else ["cifar100n"])
    actual = data.set_index(["condition", "method", "budget"]).index
    expected = pd.MultiIndex.from_product([cases, list(NAMES), BUDGETS])
    if not actual.is_unique or len(actual) != len(expected) or not actual.isin(expected).all():
        raise ValueError("Missing or duplicate CovHerding checkpoint")
    if (not data.seed.eq(0).all() or data[["annotation_sha256", "membership_key"]].isna().any().any()
            or not data.groupby("condition").annotation_sha256.nunique().eq(1).all()
            or not data[list(METRICS.values())].apply(lambda s: s.between(0, 100)).all().all()):
        raise ValueError("Unpaired annotations or invalid classifier scores")
    first = data[data.budget.eq(100)]
    if not first.groupby(["condition", first.method.str.startswith("radius_")]).membership_key.nunique().eq(1).all():
        raise ValueError("Unexpected first batch in CovHerding")
    return data.sort_values(["condition", "budget", "method"])


def scorecard(data, selected, ref, field):
    rows = []
    for case in ui.conditions_in(data):
        series = data[data.condition.eq(case)].pivot(index="budget", columns="method", values=field)
        for key in selected:
            if key == ref:
                continue
            gain = (series[key] - series[ref]).round(6)
            rows.append({"Noise": ui.condition_name(case), "Variant": NAMES[key],
                         "Accuracy (%)": series[key].mean(), "Mean gain (pp)": gain.mean(),
                         "Wins": int((gain > 0).sum()), "Ties": int((gain == 0).sum()),
                         "Losses": int((gain < 0).sum())})
    return pd.DataFrame(rows).round(3)


def draw_curves(data, selected, ref):
    rows = data[data.method.isin(selected)].copy()
    rows["method"] = rows.method.map(NAMES)
    names = [NAMES[k] for k in selected]
    for title, field in METRICS.items():
        st.subheader(title, anchor=False)
        fig = ui.comparison_chart(rows, {field: title}, names, BUDGETS, reference=NAMES.get(ref),
                                  fit_budget_axis=True, solid_lines=True, styles=STYLES)
        fig.layout.annotations = ()
        fig.update_layout(height=530, hovermode="x unified", showlegend=True,
                          legend=dict(orientation="h", y=-0.19, entrywidthmode="fraction", entrywidth=0.33),
                          margin=dict(t=14, b=140))
        fig.update_xaxes(title_text="Label budget")
        if ref:
            fig.update_yaxes(title_text="Gain over reference (pp)")
        for trace in fig.data:
            value = "%{y:.2f}%" if not ref else "%{y:+.2f} pp · %{customdata:.2f}%"
            trace.hovertemplate = trace.legendgroup + " · " + value + "<extra></extra>"
        st.plotly_chart(fig, width="stretch", key="cov9_plot_" + field, config={"displaylogo": False})


def page():
    st.title("CovHerding")
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy", key="cov9_view") or "Accuracy"
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("COVHERDING.md").read_text())
        return
    left, middle, right = st.columns([1.4, 1, 1])
    bank = BANKS[left.selectbox("Dataset and feature bank", list(BANKS), key="cov9_bank")]
    if bank == "imagenet50":
        radius = right.radio("Radius", [0.85, 0.65], horizontal=True, key="cov9_radius")
    else:
        radius = 0.65
    data = encoder_results(bank, radius)
    case = middle.selectbox("Noise condition", ui.conditions_in(data),
                            format_func=ui.condition_name, key="cov9_noise")
    st.caption("The first method selects images. The second computes target weights. "
               "MaxHerding + ProbCover is the original combination.")
    if radius == 0.85:
        st.caption("ImageNet50 radius 0.85 was chosen on clean test data. Treat these comparisons as exploratory. "
                   "MaxHerding + MaxHerding does not use a radius.")
    else:
        st.caption("ProbCover uses radius 0.65. MaxHerding + MaxHerding does not use a radius.")
    selected = st.multiselect("Methods to show", list(NAMES), default=list(NAMES),
                              format_func=NAMES.get, key="cov9_methods")
    if not selected:
        st.info("Select at least one variant.")
        return
    relative = view == "Accuracy vs. reference"
    if relative:
        ref = st.selectbox("Reference", selected, format_func=NAMES.get, key="cov9_ref")
    curves, board = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        draw_curves(data[data.condition.eq(case)], selected, ref if relative else None)
    with board:
        if not relative:
            ref = st.selectbox("Scorecard reference", selected, format_func=NAMES.get, key="cov9_score_ref")
        metric = st.radio("Evaluation", list(METRICS), horizontal=True, key="cov9_metric")
        field = METRICS[metric]
        st.caption("Each row compares the same noise setting and all 20 budgets, including the first 100 labels. "
                   "Ties count separately. Positive gains favor the listed variant.")
        scores = scorecard(data, selected, ref, field)
        if not scores.empty:
            st.dataframe(scores, hide_index=True, width="stretch")
        else:
            st.info("Choose another variant to compare with the reference.")
        budget = st.selectbox("Accuracy at label budget", BUDGETS[::-1], key="cov9_budget")
        points = data[data.budget.eq(budget)].pivot(index="condition", columns="method", values=field)
        points = points.loc[ui.conditions_in(data), selected]
        st.dataframe(points.rename(columns=NAMES, index=ui.condition_name).round(2), width="stretch")
