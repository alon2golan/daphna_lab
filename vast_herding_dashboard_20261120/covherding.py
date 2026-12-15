"""The nine CovHerding variants share a batch protocol and two evaluation classifiers."""
from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import omega_study as ui, covherding_sync as sync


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
REFERENCES = {"maxherding": "MaxHerding", "probcover": "ProbCover",
              "uherding": "U-Herding", "npc": "Netta’s NPC"}
STUDY = ui.DATA / "cov_weight_20261215"
VARIANTS = {key: f"{family} · {placement}" for family, ids in FAMILIES.items()
         for key, placement in zip(ids, PLACEMENTS)}
NAMES = {**REFERENCES, **VARIANTS}
COLORS = ("#1572CD", "#00987D", "#AA44AC", "#D34632", "#CA8500",
          "#6546BA", "#53912B", "#8C5236", "#0089B1")
STYLES = {name: (color, "solid", ("circle", "diamond", "triangle-up")[i % 3])
          for i, (name, color) in enumerate(zip(VARIANTS.values(), COLORS))}
STYLES.update({"MaxHerding": ("#80838A", "solid", "square"),
               "ProbCover": ("#172331", "solid", "diamond"),
               "U-Herding": ("#FF629A", "solid", "triangle-down"),
               "Netta’s NPC": ("#ED6D08", "solid", "cross")})
BUDGETS = list(range(100, 2001, 100))
SYNTHETIC = [f"{kind}{r}" for kind in ("sym", "asym") for r in (20, 30, 40, 50)]
METRICS = {"MLP": "mlp", "Cosine 1NN": "one_nn"}


def released_scores(bank):
    if bank == "byol":
        rows = pd.read_csv(ui.DATA / "adaptive_coverage/published_uherding/accuracy.csv")
    else:
        old = pd.read_csv(ui.DATA / "graph_variance_weight_20261211/released_controls/accuracy.csv")
        rows = old[old.bank.eq(bank)]
        path = STUDY / "released.csv"
        if path.exists():
            new = pd.read_csv(path)
            rows = pd.concat([rows, new[new.bank.eq(bank)]], ignore_index=True)
        rows = sync.overlay(rows,bank,release=True)
    return rows.assign(method="uherding")


def encoder_results(bank, radius=0.65, released=False):
    if bank not in BANKS.values() or radius not in ((0.65, 0.85) if bank == "imagenet50" else (0.65,)):
        raise ValueError("Unknown feature bank or radius")
    source = ui.DATA / "adaptive_coverage/split_20261208/exports" / bank / "accuracy.csv"
    original = pd.read_csv(source)
    # The split archive refit NPC on every label. The original method keeps only its current AUM mask.
    data = original[original.method.isin(NAMES) & original.method.ne("npc")].copy()
    if radius == 0.85:
        rerun = pd.read_csv(ui.DATA / "cov085_20261215/accuracy.csv")
        use = {*FAMILIES["MaxHerding + ProbCover"], *FAMILIES["ProbCover + ProbCover"], "probcover"}
        data = pd.concat([rerun[rerun.method.isin(use)], data[~data.method.isin(use)]], ignore_index=True)
    cases = ["clean", *SYNTHETIC] + ([] if bank == "imagenet50" else ["cifar100n"])
    first = data[data.budget.eq(100)]
    ball = first.method.str.startswith("radius_") | first.method.eq("probcover")
    if not first.groupby(["condition", ball]).membership_key.nunique().eq(1).all():
        raise ValueError("Unexpected first batch in CovHerding")
    if released:
        published = released_scores(bank)
        data = pd.concat([data[data.method.ne("uherding")], published[original.columns]], ignore_index=True)
    masks = pd.read_csv(ui.DATA / "classifier_grid_20261212/npc/accuracy.csv")
    npc = masks[masks.bank.eq(bank)]
    if not (npc.method.eq("npc") & npc.fitted_count.between(1, npc.budget) &
            npc.npc_linear.between(0, 100)).all():
        raise ValueError("Invalid NPC fit")
    data = pd.concat([data, npc[[*original.columns, "fitted_count", "npc_linear"]]], ignore_index=True)
    actual = data.set_index(["condition", "method", "budget"]).index
    expected = pd.MultiIndex.from_product([cases, list(NAMES), BUDGETS])
    gaps = {("asym50", "npc", b) for b in BUDGETS if b > 1500 and bank == "imagenet50"}
    if released:
        gaps.update((c, "uherding", b) for c in cases for b in BUDGETS if (c, "uherding", b) not in actual)
    if not actual.is_unique or not actual.isin(expected).all() or set(expected.difference(actual)) != gaps:
        raise ValueError("Missing or duplicate CovHerding checkpoint")
    if (not data.seed.eq(0).all() or data[["annotation_sha256", "membership_key"]].isna().any().any()
            or not data.groupby("condition").annotation_sha256.nunique().eq(1).all()
            or not data[list(METRICS.values())].apply(lambda s: s.between(0, 100)).all().all()):
        raise ValueError("Unpaired annotations or invalid classifier scores")
    return data.sort_values(["condition", "budget", "method"]).reset_index(drop=True)


def scorecard(data, selected, ref, field, names=NAMES):
    rows = []
    for case in ui.conditions_in(data):
        series = data[data.condition.eq(case)].pivot(index="budget", columns="method", values=field)
        for key in selected:
            if key == ref or key not in series or ref not in series:
                continue
            gain = (series[key] - series[ref]).round(6).dropna()
            if gain.empty:
                continue
            rows.append({"Noise": ui.condition_name(case), "Method": names[key], "Pairs": len(gain),
                         "Accuracy (%)": series.loc[gain.index, key].mean(), "Mean gain (pp)": gain.mean(),
                         "Wins": int((gain > 0).sum()), "Ties": int((gain == 0).sum()),
                         "Losses": int((gain < 0).sum())})
    return pd.DataFrame(rows).round(3)


def against_references(data, case, field, selected):
    """Keep the same budgets across all columns, including the per-budget best."""
    candidates = [k for k in selected if k in VARIANTS]
    values = data[data.condition.eq(case)].pivot(index="budget", columns="method", values=field)
    refs = values.reindex(columns=list(REFERENCES)).dropna().rename(columns=REFERENCES)
    refs["Best of four"] = refs.max(axis=1)
    rows = []
    for method in candidates:
        diffs = refs.rsub(values[method], axis=0).dropna().round(6)
        if len(diffs):
            row = {"Variant": VARIANTS[method]}
            for name, gain in diffs.items():
                row[name] = f"{int((gain > 0).sum())}/{len(gain)} ({gain.mean():+.2f})"
            rows.append(row)
    return pd.DataFrame(rows)


def draw_curves(data, selected, ref, labels=NAMES, styles=STYLES, prefix="cov9", require_methods=None, skip_mlp=False):
    rows = data[data.method.isin(selected)].copy()
    rows["method"] = rows.method.map(labels)
    names = [labels[k] for k in selected]
    for title, field in METRICS.items():
        if skip_mlp and field=="mlp":
            continue
        st.subheader(title, anchor=False)
        if require_methods and not data[data.method.isin(require_methods)][field].notna().any():
            st.caption("No scores for the selected ablations with this classifier yet.")
            continue
        if ref and not rows[rows.method.eq(labels[ref])][field].notna().any():
            st.info("No measured reference scores for this setting.")
            continue
        if not rows[field].notna().any():
            st.info("No measured scores for this evaluation yet.")
            continue
        fig = ui.comparison_chart(rows, {field: title}, names, BUDGETS, reference=labels.get(ref),
                                  fit_budget_axis=True, solid_lines=True, styles=styles)
        fig.layout.annotations = ()
        fig.update_layout(height=605 if len(names) > 9 else 530, hovermode="x unified", showlegend=True,
                          legend=dict(orientation="h", y=-0.19, entrywidthmode="fraction", entrywidth=0.49 if len(names) > 9 else 0.33),
                          margin=dict(t=14, b=210 if len(names) > 9 else 140))
        fig.update_xaxes(title_text="Label budget")
        if ref:
            fig.update_yaxes(title_text="Gain over reference (pp)")
        for trace in fig.data:
            value = "%{y:.2f}%" if not ref else "%{y:+.2f} pp · %{customdata:.2f}%"
            trace.hovertemplate = trace.legendgroup + " · " + value + "<extra></extra>"
        st.plotly_chart(fig, width="stretch", key=prefix + "_plot_" + field, config={"displaylogo": False})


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
    if sync.ENABLED.is_file():
        sync.live()
    source = released_scores(bank)
    complete = len(source) == (180 if bank == "imagenet50" else 200)
    released = False
    if not source.empty:
        released = st.radio("U-Herding protocol", ["Full pool · h = 1", "Authors’ release"],
                            index=int(complete), horizontal=True, key="cov_u_" + bank) == "Authors’ release"
    data = encoder_results(bank, radius, released)
    case = middle.selectbox("Noise condition", ui.conditions_in(data),
                            format_func=ui.condition_name, key="cov9_noise")
    st.caption("The first method selects images. The second computes target weights. "
               "MaxHerding + ProbCover is the original combination.")
    if radius == 0.85:
        st.caption("ImageNet50 radius 0.85 was chosen on clean test data. Treat these comparisons as exploratory. "
                   "MaxHerding + MaxHerding does not use a radius.")
    else:
        st.caption("ProbCover uses radius 0.65. MaxHerding + MaxHerding does not use a radius.")
    if released:
        n = len(source[source.condition.eq(case)])
        st.caption(f"Authors’ U-Herding uses sampled candidates and adaptive bandwidth. {n}/20 budgets available.")
    else:
        st.caption("Full-pool U-Herding uses classifier margin weights and a fixed bandwidth of 1.")
    st.caption("Netta’s NPC uses its original radius 0.65 and AUM-retained labels. Both plots use common classifiers.")
    if bank == "imagenet50" and case == "asym50":
        st.warning("NPC retained no images at 1,600 labels. Its last valid point is 1,500.")
    available = [k for k in NAMES if k in data.method.values]
    selected = st.multiselect("Methods to show", available, default=available,
                              format_func=NAMES.get, key="cov13_methods")
    if not selected:
        st.info("Select at least one variant.")
        return
    if "npc" in selected:
        with st.expander("NPC retained labels and original linear classifier"):
            native = data[(data.method == "npc") & (data.condition == case)]
            st.dataframe(native[["budget", "fitted_count", "npc_linear", "mlp", "one_nn"]].rename(
                columns={"budget":"Budget", "fitted_count":"Retained", "npc_linear":"Original linear (%)",
                         "mlp":"MLP (%)", "one_nn":"Cosine 1NN (%)"}).round(2), hide_index=True, width="stretch")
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
        side_by_side = against_references(data, case, field, selected)
        if not side_by_side.empty:
            st.subheader(f"Against all four references · {ui.condition_name(case)}", anchor=False)
            st.caption("Each cell shows wins / shared budgets (mean gain in percentage points). "
                       "Best of four takes the highest reference accuracy at each budget. "
                       "All columns use only budgets measured for all four references. Ties count as zero wins.")
            st.dataframe(side_by_side, hide_index=True, width="stretch")
        st.subheader(f"All noise settings vs. {NAMES[ref]}", anchor=False)
        st.caption("Each row compares the same noise setting and only budgets measured for both methods. "
                   "Ties count separately. Positive gains favor the listed variant.")
        scores = scorecard(data, selected, ref, field)
        if not scores.empty:
            st.dataframe(scores, hide_index=True, width="stretch")
        else:
            st.info("Choose another variant to compare with the reference.")
        budget = st.selectbox("Accuracy at label budget", BUDGETS[::-1], key="cov9_budget")
        points = data[data.budget.eq(budget)].pivot(index="condition", columns="method", values=field)
        points = points.reindex(index=ui.conditions_in(data), columns=selected)
        st.dataframe(points.rename(columns=NAMES, index=ui.condition_name).round(2), width="stretch")
