"""Oracle-free graph vote comparisons on CIFAR-100 BYOL."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


CONDITIONS = {
    "clean": "Clean",
    **{f"sym{rate}": f"Symmetric {rate}%" for rate in (30, 40, 50)},
    **{f"asym{rate}": f"Asymmetric {rate}%" for rate in (30, 40, 50)},
}
METHODS = {"npc_pct": "Released NPC", "nn_pct": "Cosine 1NN", "control_pct": "Raw six-hop",
           "candidate_pct": "AUM-rank six-hop"}
RELATIVE = "Accuracy vs. reference"
COLORS = ("#C98F00", "#8750B2", "#2563EB", "#15836C")


def _curve(scores, reference=None):
    figure = go.Figure()
    for (column, name), color in zip(METHODS.items(), COLORS):
        is_reference = column == reference
        y = scores[column] if reference is None else (scores[column] - scores[reference]).round(10)
        figure.add_trace(go.Scatter(
            x=scores["budget"], y=y, name=f"{name} (zero)" if is_reference else name,
            mode="lines" if is_reference else "lines+markers", customdata=scores[column],
            line=dict(color=color, dash="dash" if is_reference or column == "npc_pct" else "solid", width=2.5),
            hovertemplate=("%{x:,} labels · %{y:.2f}%" if reference is None
                           else "%{x:,} labels · %{y:+.2f} pp<br>Accuracy %{customdata:.2f}%")
            + "<extra>%{fullData.name}</extra>",
        ))
    figure.update_xaxes(title_text="Acquired labels", tickmode="array", tickvals=scores["budget"], tickformat=",d")
    figure.update_yaxes(title_text="Test accuracy (%)" if reference is None else "Accuracy difference (pp)",
                        zeroline=False)
    figure.update_layout(height=445, margin=dict(l=40, r=12, t=12, b=85), hovermode="x",
                         legend=dict(orientation="h", x=0, y=-0.23))
    return figure


def _table(view, key, label, reference=None):
    columns = {key: label, **METHODS}
    table = view[list(columns)].rename(columns=columns)
    formats = {name: st.column_config.NumberColumn(format="%.2f%%") for name in METHODS.values()}
    if reference is not None:
        for column in ("control_pct", "candidate_pct"):
            if column != reference:
                delta = f"{METHODS[column]} Δ (pp)"
                table[delta] = (view[column] - view[reference]).round(10)
                formats[delta] = st.column_config.NumberColumn(format="%+.2f")
    st.dataframe(table, hide_index=True, width="stretch", column_config=formats)


def show():
    st.title("CIFAR-100 · Graph votes")
    view = st.segmented_control("View", ("Accuracy", RELATIVE, "Pseudocode"), default="Accuracy",
                                key="npc_graph_aum_view", selection_mode="single")
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("NPC_GRAPH_AUM_METHODS.md").read_text(encoding="utf-8"))
        return

    pairs = pd.read_csv(Path(__file__).with_name("npc_graph_aum_pairs.csv"))
    scores = pairs.groupby(["condition", "budget"], as_index=False)[list(METHODS)].mean()
    st.caption(f"{len(pairs)} matched seed pairs · seeds 74–76 · zero clean rechecks")

    if view == RELATIVE:
        reference = st.selectbox("Reference", ("npc_pct", "control_pct", "nn_pct"),
                                 index=1, format_func=METHODS.get, key="npc_graph_aum_reference")
        st.caption(f"{METHODS[reference]} is the zero line. Each difference uses the same noise, budget and seeds.")
        condition = st.selectbox("Noise condition", tuple(CONDITIONS), index=3, format_func=CONDITIONS.get,
                                 key="npc_graph_aum_relative_noise")
        selected = scores.loc[scores["condition"] == condition]
        st.plotly_chart(_curve(selected, reference), width="stretch", config={"displaylogo": False})
        _table(selected, "budget", "Acquired labels", reference)
        return

    budgets = sorted(pairs["budget"].unique())
    budget = st.selectbox("Acquired labels for comparison", budgets, index=len(budgets) - 1,
                          format_func=lambda value: f"{value:,}", key="npc_graph_aum_budget")
    curves, scorecard = st.tabs(("Learning curves", "Scorecard"))
    with scorecard:
        rows = scores.loc[scores["budget"] == budget].set_index("condition").loc[list(CONDITIONS)].reset_index()
        _table(rows.assign(condition=rows["condition"].map(CONDITIONS)), "condition", "Noise condition")
    with curves:
        condition = st.selectbox("Noise condition", tuple(CONDITIONS), index=3, format_func=CONDITIONS.get,
                                 key="npc_graph_aum_absolute_noise")
        selected = scores.loc[scores["condition"] == condition]
        st.plotly_chart(_curve(selected), width="stretch", config={"displaylogo": False})
        st.subheader(f"Paired seeds at {budget:,} labels")
        _table(pairs.loc[(pairs["condition"] == condition) & (pairs["budget"] == budget)], "seed", "Seed")
    st.download_button("Download paired results", pairs.to_csv(index=False).encode(),
                       "npc_paired_results.csv", mime="text/csv")


if __name__ == "__main__":
    show()
