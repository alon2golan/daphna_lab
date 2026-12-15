"""Accuracy relative to MaxHerding at each label budget."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.omega_study import condition_name


BANKS = {
    "CIFAR-100": {"byol": "BYOL", "simclr": "SimCLR", "barlow": "Barlow Twins",
                  "moco": "MoCo", "fresh_simclr": "SimCLR · re-extracted"},
    "ImageNet50": {"imagenet50": "BYOL"},
    "STL-10": {"stl10": "SimCLR"},
}
METHODS = {
    "max_local": ("MaxHerding + local prototypes", "#0072B2", "circle"),
    "npc_local": ("NPC + local prototypes", "#D55E00", "diamond"),
    "agreement_npc": ("NPC + neighborhood agreement", "#009E73", "square"),
    "uncovered_support": ("Uncovered-neighbor MaxHerding", "#B454B4", "triangle-up"),
    "maxherding": ("MaxHerding", "#9299A4", "circle-open"),
    "uherding": ("U-Herding", "#E69F00", "triangle-down"),
    "probcover": ("ProbCover", "#35B9DA", "cross"),
    "npc_original": ("Netta’s NPC", "#DC3D61", "x"),
}
SELECTION_METHODS = {
    "shared_pc": ("Shared-coverage ProbCover", "#0072B2", "circle"),
    "independent_pc": ("Independent-center control", "#B454B4", "diamond"),
    **{k: METHODS[k] for k in ("maxherding", "uherding", "probcover")},
}
CASES = ["clean", *[f"{prefix}{rate}" for prefix in ("sym", "asym") for rate in (20,30,40,50)], "cifar100n"]


def figure(rows, methods=METHODS):
    ordered = rows.sort_values("budget")
    plot = go.Figure()
    gray = METHODS["maxherding"][1]
    for key, (name, color, shape) in methods.items():
        if ordered[key].isna().all():
            continue
        delta = (ordered[key] - ordered.maxherding).round(6)
        fields = [key]
        hover = "%{y:+.2f} pp · %{customdata[0]:.2f}%"
        if key == "shared_pc":
            fields.append("changed_images")
            hover += " · %{customdata[1]:,.0f} different images vs ProbCover"
        plot.add_trace(go.Scatter(
            name=name, x=ordered.budget, y=delta, customdata=ordered[fields],
            mode="lines+markers" if len(ordered)>1 else "markers", connectgaps=False,
            line=dict(color=color, width=2.5 if key == "maxherding" else 2),
            marker=dict(symbol=shape, size=8 if len(ordered)>1 else 12, color=color),
            hovertemplate=hover+"<extra>"+name+"</extra>",
        ))
    budgets = ordered.budget.tolist()
    ticks = budgets if len(budgets) <= 10 else [
        b for b in budgets if b in (budgets[0], budgets[-1]) or b % 200 == 0
    ]
    plot.update_layout(
        xaxis_title="Label budget", yaxis_title="Accuracy minus MaxHerding (pp)",
        xaxis=dict(tickvals=ticks, tickformat=",.0f", hoverformat=",.0f"),
        yaxis=dict(zeroline=True, zerolinecolor=gray, zerolinewidth=2, rangemode="tozero"),
        hovermode="x unified", height=565,
        margin=dict(l=20,r=20,t=16,b=12),
        legend=dict(orientation="h", y=-.18, x=0, entrywidth=248),
    )
    return plot


def page():
    st.title("12.12 temp tab")
    section = st.segmented_control("Section", ["12.12 comparisons", "CovHerding archive"],
                                   default="12.12 comparisons", key="dec12_section")
    if section == "CovHerding archive":
        from vast_herding_dashboard_20261120.covherding_archive import page as archive
        archive()
        return
    selection = st.toggle("Acquisition only · same classifier", value=st.query_params.get("selection") == "1",
                          key="dec12_selection_only")
    methods = SELECTION_METHODS if selection else METHODS
    data = pd.read_csv(Path(__file__).with_name("dec12_selection.csv" if selection else "dec12_scores.csv"))
    if selection:
        data["draw"] = 0
    left, middle, right = st.columns(3)
    dataset = left.selectbox("Dataset", [d for d, f in BANKS.items() if set(f).intersection(data.bank)])
    features = BANKS[dataset]
    banks = [k for k in features if k in set(data.bank)]
    if selection and "simclr" in banks:
        banks.sort(key=lambda k: k != "simclr")
    bank = middle.selectbox("Features", banks, format_func=features.get)
    data = data[data.bank.eq(bank)]
    condition = right.selectbox("Label condition", [c for c in CASES if c in set(data.condition)],
                                format_func=condition_name)
    data = data[data.condition.eq(condition)]
    if data.draw.nunique() > 1:
        budget_col, draw_col = st.columns(2)
        draw = draw_col.selectbox("Annotation draw", sorted(data.draw.unique()),
                                  format_func=lambda n: "Original" if n==0 else str(n))
        data = data[data.draw.eq(draw)]
    else:
        budget_col = st
    budget = budget_col.selectbox("Labeled images", [0, *sorted(data.budget.unique())],
                                  format_func=lambda n: "All measured budgets" if n==0 else f"{n:,}")
    if budget:
        data = data[data.budget.eq(budget)]
    if selection:
        last = data.loc[data.budget.idxmax()]
        gain = data.shared_pc - data[["maxherding", "uherding", "probcover"]].max(axis=1)
        st.markdown(f"**Shared-coverage ProbCover** beats the strongest of the three baselines "
                    f"at **{gain.gt(0).sum()}/{len(gain)}** measured budgets "
                    f"({gain.eq(0).sum()} tied, **{gain.mean():+.2f} pp** on average).")
        st.caption(f"At {last.budget:,} labels, {last.changed_images:,} selected images differ from "
                   f"plain ProbCover. All methods train the same 300-epoch MLP on all their labeled images. "
                   "Hover for counts at each budget.")
    st.caption("MaxHerding is zero. A gain of +1 pp means one percentage point higher accuracy at the same budget.")
    st.plotly_chart(figure(data, methods), width="stretch", key=f"dec12_vs_maxherding_{selection}")
    missing = [name for key,(name,_,_) in methods.items() if data[key].isna().all()]
    if missing:
        st.caption("Unavailable for this selection — " + ", ".join(missing))
    partial = [f"{name} ({data[key].count()}/{len(data)})" for key,(name,_,_) in methods.items()
               if 0 < data[key].count() < len(data)]
    if partial:
        st.caption("Partial budget coverage — " + ", ".join(partial))
    if not selection and data.npc_replay_differs.eq(True).any():
        st.caption("Netta’s NPC uses the archived original run. The rerun selected different images at "
                   f"{data.npc_replay_differs.eq(True).sum()} of these budgets.")
