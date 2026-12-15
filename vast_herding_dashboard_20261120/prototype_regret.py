"""Learning curves and paired comparisons for Prototype Regret selection."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.acquisition_review import (
    BANKS, CASES, REFS, SEEDS, condition_name, label as review_label, stat,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "prototype_regret.csv"
VIEWS = ("Accuracy", "Accuracy vs. MaxHerding", "Gain vs. parent", "Pseudocode")
ENCODERS = {"CIFAR-100": {"byol": "BYOL", "simclr": "SimCLR",
                          "barlow": "Barlow Twins", "moco": "MoCo v2+"},
            "ImageNet50": {"imagenet50": "BYOL"}}
RUNS = {"pooled": [1, 2, 3], "fresh": [1, 2], "pilot": [0],
        "one": [1], "two": [2], "three": [3]}
CORE = ["maxherding", "probcover", "uherding", "released_uherding"]
MAIN = ["cross_pc", "regret_max", "cross_max", "regret_pc", "brier_max", "brier_pc"]
COLORS = {
    "maxherding": "#90959C", "probcover": "#1689D4", "uherding": "#9555D4",
    "released_uherding": "#CF9D17", "cross_pc": "#009C76", "regret_max": "#D94A51",
    "cross_max": "#F57817", "regret_pc": "#CB52AA", "brier_max": "#00AEBB",
    "brier_pc": "#808D26", "npc_original": "#4869BE", "weighted_npc_original": "#966749",
    "typiclust": "#778FC6",
}
PALETTE = ["#1D97A0", "#8A9A28", "#C66680", "#547BB8", "#B26B2F", "#97779E",
           "#AB813C", "#4F9E60", "#C85C3B", "#659DC7", "#348777", "#AD73BB"]
METRICS = {"mlp": "Classifier (MLP)", "one_nn": "Cosine 1NN"}


def label(method):
    return "ProbCover" if method == "probcover" else review_label(method)


def aggregate(raw, bank, case, mode):
    seeds = RUNS[mode]
    d = raw[raw.bank.eq(bank) & raw.condition.eq(case) & raw.seed.isin(seeds)].copy()
    keys = ["budget", "seed", "annotation_sha256"]
    available = [m for m in CORE if m in set(d.method)]
    for metric in METRICS:
        scores = d.pivot(index=keys, columns="method", values=metric)
        # Pick the strongest control at each seed and budget before averaging.
        best = scores[available].max(axis=1, skipna=False)
        d[metric + "_best"] = best.reindex(d.set_index(keys).index).to_numpy()
        for ref, g in d.groupby("parent"):
            d.loc[g.index, metric + "_base"] = scores[ref].reindex(g.set_index(keys).index).to_numpy()
    grouped = d.groupby(["method", "parent", "budget"])
    means = grouped.mean(numeric_only=True).drop(columns="seed")
    # No substitution of pilot values into a missing repeat.
    return means.loc[grouped.seed.nunique().eq(len(seeds))].reset_index()


def select_filters(raw):
    a, b, c, e = st.columns([1, 1, 1.25, 1.4])
    dataset = a.selectbox("Dataset", list(ENCODERS), key="pr_data")
    features = ENCODERS[dataset]
    bank = b.selectbox("Features", list(features), format_func=features.get, key="pr_bank_"+dataset)
    bank_rows = raw[raw.bank.eq(bank)]
    cases = [k for k in CASES if k in set(bank_rows.condition)]
    case = c.selectbox("Noise condition", cases, format_func=condition_name, key="pr_condition_"+bank)
    observed = set(bank_rows.loc[bank_rows.condition.eq(case), "seed"])
    choices = [m for m, ids in RUNS.items() if set(ids) <= observed]
    if len(choices) == 1:
        mode = e.selectbox("Run", choices, format_func=SEEDS.get, disabled=True, key="pr_run_pilot")
    else:
        def remember_run():
            st.session_state.pr_preferred_run = st.session_state.pr_run_repeat
        st.session_state.pr_run_repeat = st.session_state.get("pr_preferred_run", "pooled")
        mode = e.selectbox("Run", choices, format_func=SEEDS.get, key="pr_run_repeat", on_change=remember_run)
    return bank, case, mode


def choose_methods(data, view):
    available = set(data.method)
    order = list(dict.fromkeys([*CORE, *MAIN, *REFS, *sorted(available)]))
    options = [m for m in order if m in available and (view != VIEWS[2] or m not in REFS)]
    saved = "pr_saved"
    if saved not in st.session_state:
        st.session_state[saved] = CORE + MAIN
    # Only explicitly edited choices change. Absent methods survive noise switches.
    key = "pr_methods"
    def remember():
        hidden = [m for m in st.session_state[saved] if m not in options]
        st.session_state[saved] = hidden + st.session_state[key]
    st.session_state[key] = [m for m in options if m in st.session_state[saved]]
    return st.multiselect("Methods", options, format_func=label, key=key, on_change=remember)


def matrix(data, metric, view, chosen):
    columns = ["method", "budget"]
    v = data.set_index(columns)
    value = v[metric]
    if view == VIEWS[1]:
        value = value - value.xs("maxherding").reindex(v.index.get_level_values("budget")).to_numpy()
    elif view == VIEWS[2]:
        value = value - v[metric+"_base"]
    return value.unstack("method").reindex(columns=chosen).dropna(axis=1, how="all").round(6)


def chart(values, metric, view, colors):
    delta = view != VIEWS[0]
    fig = go.Figure()
    for m in values:
        v = values[m].dropna()
        name = label(m)
        if len(v) != 14:
            name += f" ({len(v)}/14)"
        fig.add_scatter(x=v.index, y=v, name=name, mode="lines+markers",
                        line=dict(color=colors[m], width=2 if m in REFS else 3, dash="solid"),
                        marker=dict(size=6), connectgaps=False,
                        hovertemplate="%{x:,} labels · " + ("%{y:+.2f} pp" if delta else "%{y:.2f}%")
                                      + "<extra>%{fullData.name}</extra>")
    if delta and (view == VIEWS[2] or "maxherding" not in values):
        fig.add_hline(y=0, line_color=COLORS["maxherding"], line_width=2)
    axis = {VIEWS[0]: "Test accuracy (%)", VIEWS[1]: "Gain vs. MaxHerding (pp)",
            VIEWS[2]: "Gain vs. parent (pp)"}
    fig.update_layout(title=METRICS[metric], height=475+30*(len(values.columns)//4),
                      margin=dict(l=40, r=12, t=48, b=85), hovermode="closest",
                      xaxis=dict(title="Labeled images", tick0=200, dtick=200, tickformat=",d", range=[65,1435]),
                      yaxis=dict(title=axis[view], zeroline=False),
                      legend=dict(orientation="h", x=0, y=-.22))
    return fig


def scorecard(data, metric, chosen, panel_size):
    rows = []
    for m in chosen:
        g = data[data.method.eq(m)].dropna(subset=[metric])
        if g.empty:
            continue
        ref = g.parent.iat[0]
        candidate = m not in REFS
        rows.append({
            "Method": label(m), "Budgets": f"{len(g)}/14", "Mean accuracy (%)": round(g[metric].mean(), 2),
            "Parent": label(ref) if candidate else "—",
            "vs parent": stat(g[metric]-g[metric+"_base"]) if candidate else "—",
            f"vs best of {panel_size}": stat(g[metric]-g[metric+"_best"]),
        })
    return pd.DataFrame(rows)


def show_scores(data, chosen, view, panel_size):
    st.caption("Wins / measured budgets (mean change in percentage points). A tie counts in the denominator. "
               "The strongest reference is chosen at each budget and seed before averaging. "
               "Short runs cover only their measured budgets.")
    for metric, title in METRICS.items():
        scores = scorecard(data, metric, chosen, panel_size)
        if not scores.empty:
            st.subheader(title)
            st.dataframe(scores, hide_index=True, width="stretch", height="content")
    st.subheader("Scores by budget")
    budget = st.selectbox("Labeled images", ["All budgets", *range(100, 1401, 100)], key="pr_budget")
    for metric, title in METRICS.items():
        values = matrix(data, metric, view, chosen)
        if not values.empty:
            st.markdown(f"**{title} · {view}**")
            if budget != "All budgets":
                values = values.loc[[budget]]
            st.dataframe(values.rename(columns=label).rename_axis("Labels").round(2),
                         width="stretch", height="content")
    with st.expander("What does shared coverage add?"):
        rows = []
        for end, ref in (("max","maxherding"), ("pc","probcover"), ("release","released_uherding")):
            a, b = ("cross_"+end, "regret_"+end)
            if {a,b} <= set(data.method):
                pair = data[data.method.isin([a,b])].pivot(index="budget",columns="method",values=list(METRICS)).dropna()
                rows.append({"Selector": label(ref), **{title: stat(pair[k][a]-pair[k][b]) for k,title in METRICS.items()}})
        st.caption("Shared minus plain Prototype Regret on common budgets for all available pairs. "
                   "Choose Mean of seeds 1–2 on the main clean datasets to compare both selectors.")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")
        else:
            st.info("No matched sharing ablation for this setting.")


def page():
    st.title("Prototype Regret family")
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="pr_view") or VIEWS[0]
    if view == VIEWS[3]:
        st.markdown((HERE / "PROTOTYPE_REGRET.md").read_text(encoding="utf-8"))
        return
    raw = pd.read_csv(DATA)
    bank, case, mode = select_filters(raw)
    data = aggregate(raw, bank, case, mode)
    chosen = choose_methods(data, view)
    if not chosen:
        st.info("Choose a method measured in this setting.")
        return
    panel_size = len(set(CORE) & set(data.method))
    radius = .85 if bank == "imagenet50" else .65
    radius_note = "Fixed radius pilot" if bank not in BANKS else "Radius selected on clean pilot test accuracy"
    run_note = {
        "pilot": "Seed 0 only. Four-point screens are labeled. Synthetic rates use one shared noise draw each.",
        "pooled": "Three complete seeds required. ProbCover + Prototype Regret has two repeat seeds. Select Mean of seeds 1–2 to include it.",
        "fresh": "Both seeds required at every point.",
    }.get(mode, "Single seed.")
    if mode in ("three","pooled"):
        run_note += " Plain regret on MaxHerding was added after inspecting the seed 3 controls."
    st.caption(f"{radius_note} · δ = {radius:.2f}. {run_note}")
    if view == VIEWS[2]:
        st.caption("Zero is each method’s own selector with its original weight. The first 100 labeled images are identical within each pair.")
    elif view == VIEWS[1]:
        st.caption("MaxHerding is the gray zero line. Each difference uses the same budget, annotations and seeds.")
    if case == "cifar100n":
        st.caption("Official fixed human fine labels for training. The original clean CIFAR-100 test labels score every method.")
    if set(chosen) & {"npc_original", "weighted_npc_original"}:
        st.caption("NPC methods use their original classifier and have no matched 1NN scores in this panel.")
    curves, scores = st.tabs(["Learning curves", "Scorecard"])
    colors = {**{m: PALETTE[i % len(PALETTE)] for i,m in enumerate(sorted(set(raw.method)-set(COLORS)))}, **COLORS}
    with curves:
        for metric in METRICS:
            values = matrix(data, metric, view, chosen)
            if not values.empty:
                st.plotly_chart(chart(values, metric, view, colors), width="stretch",
                                config={"displaylogo": False}, key="pr_"+metric)
    with scores:
        refs = [label(m) for m in CORE if m in set(data.method)]
        st.caption("Reference panel · " + " · ".join(refs))
        show_scores(data, chosen, view, panel_size)
    st.download_button("Download paired results", DATA.read_bytes(), file_name=DATA.name, mime="text/csv")
