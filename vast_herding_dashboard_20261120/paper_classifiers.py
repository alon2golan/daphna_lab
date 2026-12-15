"""Post-acquisition evaluation of three published classifier rules on frozen features."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vast_herding_dashboard_20261120.budget_bands import RANGES, BUDGETS
from vast_herding_dashboard_20261120.classifier_comparison import measurements as archived_scores, budget_view, extended

SOURCE = Path(__file__).with_name("paper_classifiers.csv")
BANKS = {"CIFAR-100": {"byol": "BYOL", "simclr": "SimCLR"}, "ImageNet50": {"imagenet50": "BYOL"}}
CASES = {"clean": "Clean", **{f"{k}{r}": f"{title} {r}%" for k, title in
         [("sym", "Symmetric"), ("asym", "Asymmetric")] for r in (20, 30, 40, 50)}, "cifar100n": "CIFAR-100N · human"}
AL = {"probcover": "ProbCover", "npc": "Netta’s NPC", "maxherding": "MaxHerding", "uherding": "U-Herding"}
STYLES = {
    "local": ("Local neighbours", "#1479E7", "circle"),
    "simpleshot": ("SimpleShot", "#00835F", "square"),
    "protonet": ("ProtoNet", "#B744AC", "triangle-up"),
    "cnaps": ("Simple CNAPS", "#D04336", "diamond"),
    "global": ("Global neighbours", "#E1840F", "cross"),
    "mlp": ("MLP", "#007A92", "triangle-down"),
    "one_nn": ("1NN", "#805821", "pentagon"),
    "cosine": ("Cosine without whitening", "#574D98", "x"),
}
HEADS = {key: value[0] for key, value in STYLES.items()}
PUBLISHED = ["simpleshot", "protonet", "cnaps"]
REFERENCES = [key for key in HEADS if key != "local"]
STUDIES = {"simpleshot": "Bae", "protonet": "Bae · Pezeshkpour", "cnaps": "Bateni · Pezeshkpour"}
VIEWS = ["Accuracy", "Accuracy vs. reference", "Pseudocode"]
PAPERS = (
    "[Bae et al.](https://arxiv.org/pdf/2311.02879#page=11) used SimpleShot and ProtoNet. "
    "[Bateni et al.](https://arxiv.org/pdf/2201.05151#page=19) evaluated Simple CNAPS. "
    "[Pezeshkpour et al.](https://openreview.net/pdf?id=p3m_WpN0rEX) used ProtoNet and Simple CNAPS."
)


def measurements():
    paper = pd.read_csv(SOURCE)
    extra=extended()
    if not extra.empty:
        paper=pd.concat([paper,extra[extra.method!="random"][paper.columns]],ignore_index=True)
    keys = ["bank", "method", "condition", "budget", "seed", "draw", "membership_key",
            "annotation_sha256", "fitted_count", "test_count", "radius", "local", "global"]
    archived = archived_scores()
    data = paper.merge(archived[keys + ["mlp", "one_nn"]], on=keys, how="left",
                       validate="1:1", indicator=True)
    if not data["_merge"].eq("both").all():
        raise ValueError("The classifier histories do not match the archived labeled sets.")
    return data.drop(columns="_merge")


def plot(block, chosen, ref=None):
    fig = go.Figure()
    for key in chosen:
        name, color, marker = STYLES[key]
        values = block[key] if ref is None else (block[key] - block[ref]).round(6)
        zero = key == ref
        value = "%{y:.2f}%" if ref is None else "%{y:+.2f} pp · %{customdata:.2f}%"
        fig.add_scatter(
            x=block.budget, y=values, name=name, connectgaps=False,
            mode="lines" if zero else "lines+markers",
            line=dict(color="#858A94" if zero else color, width=3 if zero or key=="local" else 2.2, dash="solid"),
            marker=dict(size=6, symbol=marker),
            customdata=block[key] if ref is not None else None,
            hovertemplate=name+" · "+value+"<extra></extra>")
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=10, b=12), hovermode="x unified",
                      legend=dict(orientation="h", y=-.17))
    lo,hi=int(block.budget.min()),int(block.budget.max())
    ticks=[lo]+[b for b in BUDGETS if lo<b<=hi and b%(1000 if hi>2000 else 200)==0]
    fig.update_xaxes(title_text="Label budget", tickvals=ticks, tickformat=",d", hoverformat=",d",
                     range=[lo-50,hi+75])
    fig.update_yaxes(title_text="Test accuracy" if ref is None else f"Gain vs. {HEADS[ref]} (pp)",
                     ticksuffix="%" if ref is None else "", zeroline=False)
    return fig


def summary(data, refs):
    rows = []
    for method in AL:
        block = data[data.method.eq(method)]
        if block.empty:
            continue
        for key in refs:
            paired = block.dropna(subset=["local", key])
            if paired.empty:
                continue
            gain = (paired.local - paired[key]).round(6)
            rows.append({"Acquisition": AL[method], "Reference": HEADS[key],
                         "Used by": STUDIES.get(key, "Our control"),
                         "Local (%)": paired.local.mean(), "Reference (%)": paired[key].mean(),
                         "Local gain (pp)": gain.mean(), "Local wins": f"{gain.gt(0).sum()}/{len(gain)}",
                         "Ties": int(gain.eq(0).sum()), "Losses": int(gain.lt(0).sum())})
    return pd.DataFrame(rows).round(2)


def overview(data):
    rows = []
    groups = [("All", "All", data)]
    groups.extend((dataset, encoder, data[data.bank.eq(bank)]) for dataset, encoders in BANKS.items()
                  for bank, encoder in encoders.items())
    for dataset, encoder, group in groups:
        refs = {"Best of three": group[PUBLISHED].max(axis=1)}
        refs.update({HEADS[key]: group[key] for key in REFERENCES})
        for name, scores in refs.items():
            gain = (group.local - scores).dropna().round(6)
            rows.append({"Dataset": dataset, "Features": encoder, "Reference": name,
                         "Local gain (pp)": gain.mean(), "Local wins": f"{gain.gt(0).sum()}/{len(gain)}",
                         "Ties": int(gain.eq(0).sum()), "Losses": int(gain.lt(0).sum())})
    return pd.DataFrame(rows).round(2)


def page():
    st.title("Local vs. paper classifiers")
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="pcmp_view") or VIEWS[0]
    st.caption("Same labeled images and frozen features throughout. Only the classifier changes. "
               "These runs omit the papers’ meta-training and task-specific encoders.")
    st.markdown(PAPERS)
    if view == "Pseudocode":
        st.markdown(SOURCE.with_name("PAPER_CLASSIFIERS.md").read_text())
        return
    c1, c2, c3 = st.columns([1, 1, 1.35])
    dataset = c1.selectbox("Dataset", list(BANKS), key="pcmp_dataset")
    features = BANKS[dataset]
    bank = c2.selectbox("Features", list(features), format_func=features.get, key="pcmp_bank")
    cases = [c for c in CASES if bank != "imagenet50" or c != "cifar100n"]
    case = c3.selectbox("Noise condition", cases, format_func=CASES.get, key="pcmp_noise")
    controls = {"all": "All four", **AL}
    which = st.segmented_control("Acquisition method", list(controls), format_func=controls.get,
                                 default="all", key="pcmp_acquisition") or "all"
    methods = list(AL) if which == "all" else [which]
    all_data = measurements()
    data = all_data[all_data.bank.eq(bank) & all_data.condition.eq(case)
                    & all_data.method.isin(methods)].sort_values("budget")
    data=budget_view(data,"pcmp_horizon",bank,methods)
    relative = view == "Accuracy vs. reference"
    left, right = st.columns([3, 1]) if relative else (st, None)
    chosen = left.multiselect("Classifiers", list(HEADS), default=[key for key in HEADS if key != "cosine"],
                              format_func=HEADS.get, key="pcmp_selected")
    if not chosen:
        st.info("Choose a classifier to display.")
        return
    ref = right.selectbox("Reference", [*REFERENCES, "local"],
                          format_func=HEADS.get, key="pcmp_reference") if relative else None
    lines = chosen if not relative or ref in chosen else [ref, *chosen]
    if "mlp" in lines:
        st.caption("MLP uses a separate clean validation set for checkpoint selection.")
        missing = data[data.mlp.isna()]
        if not missing.empty:
            st.caption(f"There are {len(missing)} pending MLP scores at {missing.budget.min():,}–"
                       f"{missing.budget.max():,} labels. MLP comparisons use only measured pairs.")
    if "probcover" in methods:
        radius = all_data.loc[all_data.bank.eq(bank) & all_data.method.eq("probcover"), "radius"].iloc[0]
        st.caption(f"ProbCover · δ = {radius:.2f}. The earlier clean test sweep chose this radius, so this acquisition is exploratory.")
    if "npc" in methods:
        st.caption("NPC · δ = 0.65. Every classifier uses the same images retained by AUM. The x-axis counts all labels.")
        if bank == "imagenet50" and case == "asym50":
            st.caption("NPC stops at 1,500 labels. AUM retained zero images at 1,600.")
    curves, scores = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        if relative:
            st.caption(f"The gray line is {HEADS[ref]} at zero. Positive values mean higher test accuracy.")
        for method in methods:
            block = data[data.method.eq(method)]
            st.subheader(AL[method], anchor=False)
            if block.empty:
                st.caption("No measured pairs in this range.")
                continue
            st.plotly_chart(plot(block, lines, ref), width="stretch", key="pcmp_plot_"+method,
                            config={"displaylogo": False})
    with scores:
        st.caption("Local minus each displayed reference on the same labeled sets. Each budget counts once. "
                   "A single annotation draw per condition means wins across budgets are correlated.")
        refs = [key for key in lines if key != "local"]
        if refs:
            st.dataframe(summary(data, refs), hide_index=True, width="stretch")
        else:
            st.info("Add at least one reference classifier for paired gains.")
        budget = st.selectbox("Accuracy at label budget", sorted(data.budget.unique(), reverse=True), key="pcmp_budget")
        detail = data[data.budget.eq(budget)].copy()
        detail["method"] = detail.method.map(AL)
        columns = ["method", "fitted_count", "local", *refs]
        st.dataframe(detail[columns].rename(columns={"method": "Acquisition", "fitted_count": "Labels used",
                     **HEADS}).round(2), hide_index=True, width="stretch")
        with st.expander("All datasets and conditions · independent of filters"):
            st.caption("Best of three uses the highest test accuracy among SimpleShot, ProtoNet and Simple CNAPS "
                       "at each checkpoint, chosen in hindsight. Each acquisition, condition and budget counts once. "
                       "CIFAR-100 includes the human-label condition.")
            st.dataframe(overview(all_data), hide_index=True, width="stretch")
            st.download_button("Download full grid", all_data.to_csv(index=False),
                               file_name="paper_classifiers.csv", mime="text/csv", key="pcmp_all_csv")
    st.download_button("Download matched scores", data.to_csv(index=False),
                       file_name=f"{bank}_{case}_paper_classifiers.csv", mime="text/csv", key="pcmp_csv")
