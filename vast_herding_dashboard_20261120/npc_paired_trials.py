"""Paired acquisition and readout experiments from released NPC."""

from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
NAMES = {
    "npc": "Released NPC",
    "weighted_root_local": "Weighted NPC labels · Hellinger local",
    "weighted_root_global": "Weighted NPC labels · Hellinger global",
    "weighted": "Released Weighted NPC",
    "credit": "Inverse-degree NPC",
    "support": "Degree-weighted NPC",
    "lin_global": "NPC linear · global covariance",
    "lin_local": "NPC linear · local covariance",
    "nn": "Cosine 1NN",
    "raw6": "Raw six-hop",
    "lloyd": "Unweighted recentering",
    "margin": "Rival-margin recentering",
    "proto_simple": "SimpleShot CL2N",
    "pt_ncm": "Hu et al. · inductive PT+NCM",
    "proto_plain": "Centered angular prototypes",
    "proto_global": "Global-metric prototypes",
    "proto_local": "Local-metric prototypes",
    "proto_root": "Hellinger prototypes",
    "proto_root_global": "Hellinger · global metric",
    "proto_root_local": "Hellinger · local metric",
}
ARMS = {
    "Degree-weighted acquisition": (["support", "npc", "weighted", "credit"], "npc"),
    "Inverse-degree acquisition": (["credit", "npc", "weighted"], "npc"),
    "Released linear classifier": (
        ["lin_local", "lin_global", "npc", "nn", "raw6"],
        "npc",
    ),
    "Class prototypes": (
        [
            "proto_root_local",
            "proto_root_global",
            "proto_root",
            "proto_local",
            "proto_global",
            "proto_plain",
            "proto_simple",
            "pt_ncm",
            "npc",
            "weighted",
            "weighted_root_global",
            "weighted_root_local",
            "raw6",
            "nn",
        ],
        "proto_root_global",
    ),
    "Rival-margin recentering": (["margin", "lloyd", "nn", "raw6", "npc"], "lloyd"),
}
CONDITIONS = {
    "clean": "Clean",
    **{
        f"{kind}{n}": f"{label} {n}%"
        for kind, label in (("sym", "Symmetric"), ("asym", "Asymmetric"))
        for n in (30, 40, 50)
    },
}


def show():
    st.title("CIFAR-100 · Paired NPC experiments")
    view = st.segmented_control(
        "View",
        ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
        default="Accuracy",
        selection_mode="single",
    )
    selected = st.selectbox(
        "Experiment", list(ARMS), index=list(ARMS).index("Class prototypes")
    )
    methods, default_ref = ARMS[selected]
    if view == "Pseudocode":
        sections = (HERE / "NPC_PAIRED_METHODS.md").read_text().split("\n## ")
        st.markdown(sections[0])
        section = next(x for x in sections[1:] if x.splitlines()[0] == selected)
        st.markdown("## " + section)
        with st.expander("Pilot inventory"):
            st.markdown((HERE / "NPC_PAIRED_PILOTS.md").read_text())
        return
    small = (
        selected == "Class prototypes"
        and st.radio(
            "Confirmation grid",
            ["100–400 labels · seeds 80–82", "400–2,000 labels · seeds 77–79"],
            horizontal=True,
        )
        == "100–400 labels · seeds 80–82"
    )
    if small:
        st.caption(
            "The 12 symmetric-noise cells were specified before scoring seeds 80–82. The other 16 cells are secondary."
        )
    candidate = methods[0]
    filename = "npc_low_budget.csv" if small else "npc_paired_trials.csv"
    pairs = pd.read_csv(HERE / filename)
    conditions = list(CONDITIONS)
    if (
        selected == "Degree-weighted acquisition"
        and st.radio(
            "Settings",
            ["Primary · noisy, 800–2,000 labels", "All budgets and conditions"],
            horizontal=True,
        )
        == "Primary · noisy, 800–2,000 labels"
    ):
        conditions = [condition for condition in conditions if condition != "clean"]
        pairs = pairs[pairs.condition.isin(conditions) & pairs.budget.ge(800)]
    if (
        small
        and st.radio(
            "Settings",
            ["Primary · symmetric noise", "All noise conditions"],
            horizontal=True,
        )
        == "Primary · symmetric noise"
    ):
        conditions = ["sym30", "sym40", "sym50"]
        pairs = pairs[pairs.condition.isin(conditions)]
    cols = [f"{m}_pct" for m in methods]
    scores = pairs.groupby(["condition", "budget"], sort=False)[cols].mean()
    st.caption(
        f"CIFAR-100 BYOL · 10,000 test images · seeds {min(pairs.seed)}–{max(pairs.seed)} · {len(scores)} settings · zero clean rechecks"
    )
    if selected == "Class prototypes":
        st.caption(
            "Released NPC measures the full predictor change. Hellinger · global metric isolates the local covariance. "
            "Weighted NPC has its own paired acquisition trajectory."
        )
        candidate = st.selectbox(
            "Prediction rule",
            ["proto_root_local", "weighted_root_local", "proto_local"],
            format_func=NAMES.get,
        )
        default_ref = {
            "proto_root_local": "proto_root_global",
            "weighted_root_local": "weighted_root_global",
            "proto_local": "proto_global",
        }[candidate]
    ref = default_ref
    if view == "Accuracy vs. reference":
        ref = st.selectbox(
            "Reference",
            methods,
            index=methods.index(default_ref),
            format_func=NAMES.get,
        )
    delta = scores[candidate + "_pct"].sub(scores[ref + "_pct"]).round(8)
    per_seed = (
        pairs.assign(gain=pairs[candidate + "_pct"] - pairs[ref + "_pct"])
        .groupby("seed")
        .gain.mean()
    )
    if view == "Accuracy vs. reference":
        st.write(
            f"**{NAMES[candidate]} vs. {NAMES[ref]}** · {delta.mean():+.2f} pp · "
            f"{int((delta > 0).sum())}/{len(scores)} wins · {int((delta >= 1).sum())}/{len(scores)} gains of at least 1 pp."
        )
        st.caption(
            "Mean paired gain by seed · "
            + " · ".join(f"{seed} {d:+.2f} pp" for seed, d in per_seed.items())
        )
    if view == "Accuracy":
        curve_panel, scorecard = st.tabs(["Learning curves", "Scorecard"])
        with scorecard:
            budgets = sorted(pairs.budget.unique())
            budget = st.selectbox(
                "Acquired labels for comparison", budgets, index=len(budgets) - 1
            )
            frame = scores.xs(budget, level="budget").reindex(conditions)
            st.dataframe(
                frame.rename(
                    index=CONDITIONS, columns={m + "_pct": NAMES[m] for m in methods}
                ).round(2),
                width="stretch",
            )
    else:
        curve_panel = st.container()
    with curve_panel:
        condition = st.selectbox(
            "Noise condition",
            conditions,
            index=conditions.index("sym50"),
            format_func=CONDITIONS.get,
        )
        chart = scores.loc[condition].copy()
        if view == "Accuracy vs. reference":
            chart = chart.sub(chart[ref + "_pct"], axis=0)
        chart = chart.rename(columns={m + "_pct": NAMES[m] for m in methods})
        displayed = st.multiselect(
            "Curves",
            methods,
            default=list(dict.fromkeys([candidate, ref, "npc"])),
            format_func=NAMES.get,
        )
        if displayed:
            st.line_chart(
                chart[[NAMES[m] for m in displayed]],
                x_label="Acquired labels",
                y_label="Paired difference (pp)"
                if view == "Accuracy vs. reference"
                else "Test accuracy (%)",
            )
        st.dataframe(chart.round(2), width="stretch")
    st.subheader(f"All {len(scores)} paired settings")
    all_cells = (
        delta if view == "Accuracy vs. reference" else scores[candidate + "_pct"]
    )
    st.dataframe(
        all_cells.unstack().reindex(conditions).rename(index=CONDITIONS).round(2),
        width="stretch",
    )
    with st.expander("Individual seed pairs"):
        seed_rows = pairs[["condition", "budget", "seed", *cols]].copy()
        seed_rows.insert(
            3,
            "Paired gain (pp)",
            (pairs[candidate + "_pct"] - pairs[ref + "_pct"]).round(2),
        )
        st.dataframe(
            seed_rows.rename(columns={m + "_pct": NAMES[m] for m in methods}),
            hide_index=True,
        )
    st.download_button(
        "Download all paired accuracies",
        pairs.to_csv(index=False),
        filename,
        mime="text/csv",
    )


if __name__ == "__main__":
    show()
