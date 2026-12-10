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
    "npc": "Netta NPC",
    "weighted_npc": "Netta Weighted NPC",
}
STYLES = {
    ARMS["npc"]: ("#332288", "solid", "star"),
    ARMS["weighted_npc"]: ("#008899", "solid", "x"),
    ARMS["probcover"]: ("#CB402D", "solid", "triangle-down"),
    ARMS["uncovered_support"]: ("#0072B2", "solid", "circle"),
    ARMS["inner_bootstrap_support"]: ("#E69F00", "solid", "diamond"),
    ARMS["outer_bootstrap_support"]: ("#A33FA1", "solid", "triangle-up"),
    ARMS["uherding"]: ("#009E73", "solid", "cross"),
    ARMS["maxherding"]: ("#808080", "solid", "square"),
}
FILES = {
    "adaptive_coverage/published_npc/accuracy.csv": ["npc", "weighted_npc"],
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


ENCODERS = {"BYOL": "byol", "Barlow Twins": "barlow", "MoCo v2+": "moco", "SimCLR": "simclr", "ImageNet50 · BYOL": "imagenet50"}
FAMILIES = {"gaussian": "Gaussian", "radius": "Radius", "hybrid": "Original hybrid", "literal": "Kernel-weighted radius"}
VARIANTS = {"count": "plain", "inner_bootstrap": "neighbors · bootstrap", "outer_bootstrap": "center · bootstrap",
            "inner_lc5": "neighbors · 5-NN", "outer_lc5": "center · 5-NN"}
NAMES = {**ARMS, **{f"{f}_{v}": f"{family} · {variant}" for f, family in FAMILIES.items()
                    for v, variant in VARIANTS.items()}}

FAMILY_COLORS = {"gaussian": "#375A9E", "radius": "#A5511F", "hybrid": "#307E54", "literal": "#8A549E"}
PLACEMENT_MARKERS = {"count": "square", "inner_bootstrap": "circle", "outer_bootstrap": "diamond",
                     "inner_lc5": "triangle-up", "outer_lc5": "triangle-down"}
for family, color in FAMILY_COLORS.items():
    for placement, marker in PLACEMENT_MARKERS.items():
        STYLES[NAMES[f"{family}_{placement}"]] = (color, "solid", marker)


def encoder_results(encoder):
    base = ui.DATA / "adaptive_coverage"
    frames = []
    if encoder == "byol":
        frames.append(measurements())
    path = base / "split_20261208/exports" / encoder / "accuracy.csv"
    if path.exists():
        # Compare heads fitted within the same campaign, including its references.
        frames = [pd.read_csv(path)]
    elif encoder == "barlow":
        archived = pd.read_csv(base / "barlow_transfer/accuracy.csv")
        frames.append(archived[archived.method.isin(ARMS)])
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    keys = ["method", "condition", "budget", "seed"]
    if frame.groupby(["condition","seed"]).annotation_sha256.nunique().gt(1).any():
        raise ValueError("Mismatched annotation vectors")
    if frame.groupby(keys)[["mlp","one_nn"]].nunique().gt(1).any().any():
        raise ValueError("Conflicting archived checkpoint")
    return frame.groupby(keys, as_index=False, sort=False).first()


def matched_summary(data):
    rows = []
    keys = ["condition", "budget", "seed", "annotation_sha256"]
    for method in data.method.unique():
        family, _, variant = method.partition("_")
        original_refs = {"uncovered_support": ["maxherding", "probcover", "npc"],
                         "inner_bootstrap_support": ["uncovered_support", "maxherding"],
                         "outer_bootstrap_support": ["uncovered_support", "maxherding"]}
        if family not in FAMILIES and method not in original_refs:
            continue
        reference = "probcover" if family == "radius" else "maxherding"
        refs = [reference]
        if variant != "count":
            refs.append("uncovered_support" if family == "hybrid" else family+"_count")
        if variant.endswith("lc5"):
            placement = variant.split("_")[0]
            refs.append(placement+"_bootstrap_support" if family == "hybrid" else method.replace("lc5","bootstrap"))
        refs = original_refs.get(method, refs) + ["maxherding", "uherding", "probcover", "npc"]
        for ref in dict.fromkeys(refs):
            pair = data[(data.method==method)&(data.budget>100)].merge(data[data.method==ref], on=keys, validate="one_to_one")
            for metric in ("mlp","one_nn"):
                delta = (pair[metric+"_x"]-pair[metric+"_y"]).round(6).dropna()
                if len(delta):
                    wins = delta.gt(0).groupby(pair.loc[delta.index,"condition"]).mean()
                    rows.append([NAMES[method], NAMES[ref], metric, len(delta), int((delta>0).sum()),
                                 round(delta.mean(),2), int((wins>.5).sum()), len(wins)])
    return pd.DataFrame(rows, columns=["Method","Reference","Evaluation","Paired budgets × conditions","Wins",
                                       "Mean gain (pp)","Conditions winning most available budgets","Paired conditions"])


def uncertainty_comparison(data, metric):
    scores = data[data.budget > 100].pivot(
        index=["condition", "budget", "seed", "annotation_sha256"], columns="method", values=metric)
    rows = []
    for name in scores.columns:
        if not name.endswith("_lc5"):
            continue
        family, placement, _ = name.split("_")
        bootstrap = placement + "_bootstrap_support" if family == "hybrid" else name.replace("_lc5", "_bootstrap")
        plain = "uncovered_support" if family == "hybrid" else family + "_count"
        if bootstrap not in scores or plain not in scores:
            continue
        paired = scores[[name, bootstrap, plain]].dropna()
        if paired.empty:
            continue
        vs_boot = (paired[name] - paired[bootstrap]).round(6)
        vs_plain = (paired[name] - paired[plain]).round(6)
        joint = (vs_boot > 0) & (vs_plain > 0)
        by_setting = joint.groupby(level="condition").mean()
        rows.append([NAMES[name], len(paired), int((vs_boot > 0).sum()), round(vs_boot.mean(), 2),
                     int((vs_plain > 0).sum()), round(vs_plain.mean(), 2), int(joint.sum()),
                     int((by_setting > 0.5).sum()), len(by_setting)])
    return pd.DataFrame(rows, columns=["5-NN variant", "Paired comparisons", "Wins vs bootstrap",
                        "Gain vs bootstrap (pp)", "Wins vs plain", "Gain vs plain (pp)", "Wins vs both",
                        "Settings beating both on >50% of budgets", "Settings evaluated"])


def page():
    st.title("CovHerding")
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy", key="cov_view") or "Accuracy"
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("COVHERDING.md").read_text())
        return
    encoder = st.selectbox("Dataset and feature bank", list(ENCODERS))
    data = encoder_results(ENCODERS[encoder])
    if data.empty:
        st.info("No verified accuracy export for this feature bank yet.")
        return
    imagenet = ENCODERS[encoder] == "imagenet50"
    expected = 4500 if imagenet else 5000
    st.caption(f"{len(data):,} of {expected:,} planned checkpoints verified · 25 methods · seed 0.")
    if imagenet and len(data) == 4495:
        st.caption("All evaluation jobs finished. At 50% asymmetric noise, Netta NPC’s AUM filter retained zero labels at budget 1,600. Its last available accuracy is at 1,500 labels.")
    group = st.radio("Comparison group", ["Original comparisons", "ProbCover", "MaxHerding"],
                     horizontal=True, key="cov_group")
    mixed = {"uncovered_support", "inner_bootstrap_support", "outer_bootstrap_support"}
    if group == "Original comparisons":
        keep = data.method.isin(ARMS)
    else:
        common = data.method.isin(mixed) | data.method.str.startswith(("hybrid_", "literal_"))
        if group == "ProbCover":
            keep = common | data.method.isin(["probcover", "npc", "weighted_npc"]) | data.method.str.startswith("radius_")
        else:
            keep = common | data.method.isin(["maxherding", "uherding"]) | data.method.str.startswith("gaussian_")
    data = data.loc[keep].copy()
    choices = [name for method,name in NAMES.items() if method in set(data.method)]
    selected = st.multiselect("Methods to show", choices, default=choices, key=f"cov_methods_{group}")
    if not selected:
        st.info("Select at least one method to display.")
        return
    data = data[data.method.map(NAMES).isin(selected)].copy()
    curves, scorecard = st.tabs(["Learning curves", "Scorecard"])
    with scorecard:
        metric = st.radio("Evaluation", ["MLP", "1NN"], horizontal=True)
        field = "mlp" if metric == "MLP" else "one_nn"
        comparison = uncertainty_comparison(data, field)
        if not comparison.empty:
            st.subheader("5-NN vs bootstrap and plain weighting")
            st.dataframe(comparison, hide_index=True)
        st.subheader("Matched results across noise settings")
        st.caption("Comparisons use paired budgets from 200 to 2,000 labels.")
        summary = matched_summary(data)
        st.dataframe(summary[summary.Evaluation.eq(field)], hide_index=True)
        budget = st.selectbox("Accuracy at label budget", sorted(data.budget.unique(), reverse=True))
        table = data[data.budget.eq(budget)].pivot(index="condition", columns="method", values=field)
        st.dataframe(table.rename(columns=NAMES, index=ui.condition_name))
    with curves:
        conditions = ui.conditions_in(data)
        condition = st.selectbox("Noise condition", conditions, index=conditions.index("clean") if "clean" in conditions else 0,
                                 format_func=ui.condition_name)
        data = data[data.condition.eq(condition)].copy()
        data["method"] = data.method.map(NAMES)
        available = [name for name in selected if name in set(data.method)]
        if not available:
            st.info("No verified checkpoints for this selection.")
            return
        ref = None
        if view == "Accuracy vs. reference":
            default = "ProbCover" if group == "ProbCover" else "MaxHerding"
            ref = st.selectbox("Reference", available, index=available.index(default) if default in available else 0)
        for field, title in (("mlp", "MLP"), ("one_nn", "Cosine 1NN")):
            st.subheader(title)
            fig = ui.comparison_chart(data, {field: title}, available, sorted(data.budget.unique()), reference=ref,
                                      fit_budget_axis=True, solid_lines=True, styles=STYLES)
            st.plotly_chart(fig, width="stretch", key="cov_plot_" + field)
