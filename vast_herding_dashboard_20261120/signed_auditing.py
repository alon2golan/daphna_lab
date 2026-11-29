"""Matched signed and LowBudgetAUM rechecks on Netta's released NPC pipeline."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


CONDITIONS = {
    "clean": "Clean",
    **{f"sym{rate}": f"Symmetric {rate}%" for rate in (30, 40, 50)},
    **{f"asym{rate}": f"Asymmetric {rate}%" for rate in (30, 40, 50)},
}
AUM = "LowBudgetAUM rechecks"
SIGNED = "Signed rechecks"
RELATIVE = "Accuracy vs. LowBudgetAUM"


def _curve(scores, relative):
    figure = go.Figure()
    for name, key, color, dash in (
        (AUM, "aum_pct", "#C98F00", "dash"),
        (SIGNED, "signed_pct", "#15836C", "solid"),
    ):
        values = scores[key] - scores["aum_pct"] if relative else scores[key]
        figure.add_trace(go.Scatter(
            x=scores["budget"], y=values, name=f"{AUM} (zero)" if relative and key == "aum_pct" else name,
            mode="lines+markers", line=dict(color=color, dash=dash, width=2.5),
            customdata=scores[["aum_pct", "signed_pct"]],
            hovertemplate=("%{x:,} noisy labels · %{y:+.2f} pp" if relative else "%{x:,} noisy labels · %{y:.2f}%")
            + "<br>AUM %{customdata[0]:.2f}% · Signed %{customdata[1]:.2f}%<extra>%{fullData.name}</extra>",
        ))
    figure.update_xaxes(title_text="Acquired noisy labels", tickmode="array", tickvals=scores["budget"], tickformat=",d")
    figure.update_yaxes(title_text="Accuracy difference (pp)" if relative else "Test accuracy (%)",
                        ticksuffix="" if relative else "%", zeroline=False)
    figure.update_layout(height=445, margin=dict(l=40, r=12, t=12, b=85), hovermode="x",
                         legend=dict(orientation="h", x=0, y=-0.23))
    return figure


def _table(frame, row, label):
    columns = {row: label, "requests": "Clean rechecks", "aum_pct": AUM, "signed_pct": SIGNED,
               "delta_pp": "Signed − AUM (pp)"}
    table = frame[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        AUM: st.column_config.NumberColumn(format="%.2f%%"),
        SIGNED: st.column_config.NumberColumn(format="%.2f%%"),
        columns["delta_pp"]: st.column_config.NumberColumn(format="%+.2f"),
    })


def show():
    st.title("CIFAR-100 · Signed auditing")
    st.warning("Oracle-assisted pilot. Both arms use clean answers for 10% of acquired images. "
               "The gains apply to choosing rechecks when a clean oracle is available.")
    view = st.segmented_control("View", ("Accuracy", RELATIVE, "Pseudocode"), default="Accuracy",
                                key="signed_auditing_view", selection_mode="single")
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("SIGNED_AUDIT_METHODS.md").read_text(encoding="utf-8"))
        return

    source = Path(__file__).with_name("signed_audit_pairs.csv")
    pairs = pd.read_csv(source)
    scores = pairs.groupby(["condition", "budget"], as_index=False)[
        ["requests", "aum_pct", "signed_pct", "delta_pp"]
    ].mean()
    scores["requests"] = scores["requests"].astype(int)
    noisy = scores.loc[scores["condition"] != "clean", "delta_pp"]
    st.caption(f"{len(pairs)} paired fits · three seeds · {int((noisy > 0).sum())}/{len(noisy)} noisy settings won "
               f"· {noisy.mean():+.2f} pp on noisy settings")
    if view == RELATIVE:
        st.caption("LowBudgetAUM rechecks are the zero line. Each point compares the same budget, noise and seeds.")
        condition = st.selectbox("Noise condition", tuple(CONDITIONS), index=3, format_func=CONDITIONS.get,
                                 key="signed_auditing_relative_noise")
        selected = scores.loc[scores["condition"] == condition]
        st.plotly_chart(_curve(selected, relative=True), width="stretch", config={"displaylogo": False})
        _table(selected, "budget", "Acquired noisy labels")
        return

    st.caption("Released NPC on BYOL. Both methods buy clean rechecks equal to 10% of the acquired noisy labels.")
    budget = st.selectbox("Acquired labels for comparison", sorted(pairs["budget"].unique()), index=4,
                          format_func=lambda value: f"{value:,}", key="signed_auditing_budget")
    scorecard, curves = st.tabs(("Scorecard", "Learning curves"))
    with scorecard:
        rows = scores.loc[scores["budget"] == budget].set_index("condition").loc[list(CONDITIONS)].reset_index()
        _table(rows.assign(condition=rows["condition"].map(CONDITIONS)), "condition", "Noise condition")
    with curves:
        condition = st.selectbox("Noise condition", tuple(CONDITIONS), index=3, format_func=CONDITIONS.get,
                                 key="signed_auditing_absolute_noise")
        selected = scores.loc[scores["condition"] == condition]
        st.plotly_chart(_curve(selected, relative=False), width="stretch", config={"displaylogo": False})
        st.subheader(f"Paired seeds at {budget:,} labels")
        _table(pairs.loc[(pairs["condition"] == condition) & (pairs["budget"] == budget)], "seed", "Seed")
    st.download_button("Download all paired results", source.read_bytes(), "signed_audit_pairs.csv", mime="text/csv")
