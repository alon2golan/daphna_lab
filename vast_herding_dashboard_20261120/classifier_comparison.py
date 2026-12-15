"""One acquisition history, four classifiers. Keep annotation draws separate."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vast_herding_dashboard_20261120.budget_bands import RANGES, BUDGETS


BANKS = {"CIFAR-100": {"byol": "BYOL", "simclr": "SimCLR"}, "ImageNet50": {"imagenet50": "BYOL"}}
CASES = {'clean':'Clean', **{f'{k}{r}': f'{title} {r}%' for k,title in
         [('sym','Symmetric'),('asym','Asymmetric')] for r in (20,30,40,50)}, 'cifar100n':'CIFAR-100N · human'}
AL = {'probcover':'ProbCover','npc':'Netta’s NPC','maxherding':'MaxHerding','uherding':'U-Herding'}
ACQUISITIONS = {**AL, 'random':'Random'}
STYLES = {
    'local': ('Local neighbours','#1479E7','circle'),
    'global': ('Global neighbours','#F08316','diamond'),
    'one_nn': ('1NN','#A457D6','triangle-up'),
    'mlp': ('MLP','#069C78','square'),
}
# One preselected ProbCover graph per feature bank, shared by every classifier.
RADIUS = {"byol": 0.65, "simclr": 0.65, "imagenet50": 0.85}
SOURCE = Path(__file__).with_name("classifier_scores.csv")
RANDOM = SOURCE.with_name("classifier_random_byol.csv")
EXTENSION = SOURCE.with_name("classifier_imagenet50_extension.csv")
FITS = SOURCE.parents[1] / "matched_research/omega_search/cov085_20261215/basic.csv"
HEADS = {key: style[0] for key, style in STYLES.items()}
VIEWS = ["Accuracy", "Accuracy vs. reference", "Pseudocode"]


def extended():
    path=SOURCE.with_name("classifier_long.csv")
    if not path.exists():
        return pd.DataFrame()
    ext=pd.read_csv(path)
    assert ext.budget.isin(range(2500,10001,500)).all()
    assert (ext.fitted_count<=ext.budget).all()
    return ext

def budget_view(data, key, bank, methods):
    sel=st.segmented_control("Budget range",list(RANGES),default="100–10,000",key=key) or "100–10,000"
    budgets=BUDGETS[RANGES[sel]]
    data=data[data.budget.isin(budgets)]
    if "probcover" in methods and bank=="imagenet50" and budgets[-1]>9000:
        st.caption("At 9,047 labels ProbCover covered the entire pool. The 9,500 and 10,000 points break zero-gain ties by lowest unused image ID.")
    gaps=[ACQUISITIONS.get(m,m.title()) for m in methods if data[data.method==m].budget.nunique()<len(budgets)]
    if gaps:st.caption("Results are incomplete for "+", ".join(gaps)+". Only available measurements are plotted.")
    if data.empty:
        st.info("No measurements available for this combination yet.")
        st.stop()
    return data

def measurements():
    raw = pd.read_csv(SOURCE)
    # pc_tuned was tuned on 1NN. Use it only for ImageNet50 where it also won the MLP sweep.
    primary = raw.bank.isin(RADIUS)
    ordinary = raw.method.isin(["maxherding", "uherding", "npc"])
    pc = raw.method.eq("probcover") & raw.bank.isin(["byol", "simclr"])
    tuned = raw.method.eq("pc_tuned") & raw.bank.eq("imagenet50")
    data = raw[primary & (ordinary | pc | tuned)].copy()
    data["method"] = data.method.replace({"pc_tuned": "probcover"})
    if EXTENSION.is_file():
        extra = pd.read_csv(EXTENSION)
        assert extra.bank.eq("imagenet50").all() and extra.method.eq("probcover").all()
        assert extra.budget.gt(1400).all()
        if FITS.is_file():
            keys = ["method", "condition", "budget", "membership_key"]
            fits = pd.read_csv(FITS)
            extra = extra.merge(fits[keys + ["mlp"]], how="left", on=keys, validate="1:1", indicator=True)
            if not extra["_merge"].eq("both").all():
                raise ValueError("ImageNet50 classifier histories do not match the saved labeled images.")
            extra = extra.drop(columns="_merge")
        data = pd.concat([data, extra], ignore_index=True)
    extra=extended()
    if not extra.empty:
        data=pd.concat([data,extra[extra.method!="random"]],ignore_index=True)
    coverage = data[data.method.eq("probcover")]
    if not coverage.radius.eq(coverage.bank.map(RADIUS)).all():
        raise ValueError("ProbCover radius does not match the selected feature bank.")
    assert not data.duplicated(["bank", "condition", "method", "budget"]).any()
    assert data.groupby(["bank", "condition"]).annotation_sha256.nunique().eq(1).all()
    assert data.seed.eq(0).all() and data.draw.eq(0).all()
    return data.drop(columns="five_nn").sort_values("budget")


def random_scores(clean):
    rows = pd.read_csv(RANDOM)
    assert rows.bank.eq("byol").all() and rows.condition.eq("clean").all()
    assert rows.method.eq("random").all() and rows.seed.eq(0).all()
    assert rows.budget.tolist() == list(range(100, 2001, 100))
    assert rows.fitted_count.eq(rows.budget).all() and rows.test_count.eq(10000).all()
    assert set(rows.annotation_sha256) == set(clean.annotation_sha256)
    assert set(rows.membership_key).isdisjoint(clean.membership_key)
    more=extended()
    if not more.empty:
        more=more[(more.method=="random")&(more.condition=="clean")][rows.columns]
        rows=pd.concat([rows,more],ignore_index=True)
    return rows


def plot(block, chosen, ref=None):
    fig = go.Figure()
    for key in chosen:
        name, color, marker = STYLES[key]
        values = block[key] if ref is None else (block[key] - block[ref]).round(6)
        if values.isna().all():
            continue
        zero = key == ref
        value = "%{y:.2f}%" if ref is None else "%{y:+.2f} pp · %{customdata:.2f}%"
        fig.add_scatter(
            x=block.budget, y=values, name=name, connectgaps=False,
            mode="lines" if zero else "lines+markers",
            line=dict(color="#858A94" if zero else color, width=3 if zero or key=="local" else 2.2, dash="solid"),
            marker=dict(size=6, symbol=marker),
            customdata=block[key] if ref is not None else None,
            hovertemplate=name+" · "+value+"<extra></extra>")
    fig.update_layout(height=425, margin=dict(l=10, r=10, t=10, b=12), hovermode="x unified",
                      legend=dict(orientation="h", y=-.17))
    lo,hi=int(block.budget.min()),int(block.budget.max())
    ticks=[lo]+[b for b in BUDGETS if lo<b<=hi and b%(1000 if hi>2000 else 200)==0]
    fig.update_xaxes(title_text="Label budget", tickvals=ticks, tickformat=",d", hoverformat=",d",
                     range=[lo-50,hi+75])
    fig.update_yaxes(title_text="Test accuracy" if ref is None else f"Gain vs. {HEADS[ref]} (pp)",
                     ticksuffix="%" if ref is None else "", zeroline=False)
    return fig


def scorecard(data, chosen, ref):
    rows = []
    for method in ACQUISITIONS:
        g = data[data.method.eq(method)]
        for key in chosen:
            if key == ref:
                continue
            paired = g.dropna(subset=[key, ref])
            if paired.empty:
                continue
            gain = (paired[key] - paired[ref]).round(6)
            rows.append({"Acquisition": ACQUISITIONS[method], "Classifier": HEADS[key],
                         "Mean accuracy (%)": paired[key].mean(), f"{HEADS[ref]} (%)": paired[ref].mean(),
                         "Mean gain (pp)": gain.mean(), "Wins": f"{gain.gt(0).sum()}/{len(gain)}",
                         "Ties": int(gain.eq(0).sum())})
    return pd.DataFrame(rows).round(2)


def page():
    st.title("Local and Global Neighbours")
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="heads_view") or VIEWS[0]
    if view == "Pseudocode":
        st.markdown(SOURCE.with_name("CLASSIFIER_COMPARISON.md").read_text())
        return

    data = measurements()
    c1, c2, c3 = st.columns([1, 1, 1.35])
    dataset = c1.selectbox("Dataset", list(BANKS), key="heads_dataset")
    features = BANKS[dataset]
    bank = c2.selectbox("Features", list(features), format_func=features.get, key="heads_bank")
    data = data[data.bank.eq(bank)]
    case = c3.selectbox("Noise condition", [c for c in CASES if c in set(data.condition)],
                        format_func=CASES.get, key="heads_condition")
    data = data[data.condition.eq(case)]
    has_random = bank == "byol" and case == "clean"
    controls = {"all":"All four AL methods" if has_random else "All four", **AL}
    if has_random:
        controls["random"] = "Random"
    which = st.segmented_control("Acquisition method", list(controls), format_func=controls.get,
                                 default="all", key="heads_acquisition") or "all"
    if which not in controls:
        which = "all"
    methods = list(AL) if which == "all" else [which]
    if which == "random":
        data = random_scores(data)
        st.caption("Uniform sampling without replacement from 45,000 training images. "
                   "All three classifiers use the same first B images of one shuffle (seed 0) at budget B.")
    else:
        data = data[data.budget.between(100, 10000) & data.method.isin(methods)]
    data=budget_view(data,"heads_horizon",bank,methods)
    available = [key for key in HEADS if key in data]
    refs = [key for key in ["mlp","one_nn","global","local"] if key in available]
    prefix = "heads_random_" if which == "random" else "heads_"
    left, right = st.columns([3,1])
    chosen = left.multiselect("Classifiers", available, default=available, format_func=HEADS.get,
                              key=prefix+"selected")
    ref = right.selectbox("Reference" if view == "Accuracy vs. reference" else "Scorecard reference", refs,
                          format_func=HEADS.get, key=prefix+"reference")
    if not chosen:
        st.info("Choose a classifier to display.")
        return
    relative = view == "Accuracy vs. reference"
    lines = chosen if not relative or ref in chosen else [ref, *chosen]
    if "probcover" in methods:
        st.caption(f"ProbCover · δ = {RADIUS[bank]:.2f} for this feature bank. The clean test MLP sweep selected the radius, so these results are exploratory.")
    if "npc" in methods:
        st.caption("NPC keeps its original radius of 0.65. Every classifier uses the same AUM-retained images. The MLP is a separate evaluation on those images.")
    if "mlp" in data and data.mlp.isna().any() and ("mlp" in lines or ref == "mlp"):
        st.caption(f"{data.mlp.isna().sum()} MLP scores are pending. Comparisons use only measured pairs.")
    if "npc" in methods and bank=="imagenet50" and case=="asym50":
        st.caption("NPC ends at 1,500 labels because AUM retained zero images at 1,600.")
    curves, scores = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        if relative:
            st.caption(f"The gray line is {HEADS[ref]} at zero. Positive values mean higher accuracy on the same labeled set.")
        for method in methods:
            block = data[data.method.eq(method)]
            st.subheader(ACQUISITIONS[method], anchor=False)
            if block.empty:
                st.caption("No measured pairs in this range.")
                continue
            fig = plot(block, lines, ref if relative else None)
            if fig.data:
                st.plotly_chart(fig, width="stretch", key="heads_plot_"+method, config={"displaylogo":False})
            else:
                st.info("No paired scores are available for this selection.")
    with scores:
        st.caption(f"Each row compares against {HEADS[ref]} at the same budgets. Wins require a positive gain. Ties count in the total.")
        summary = scorecard(data, chosen, ref)
        if summary.empty:
            st.info("Choose another classifier alongside the reference to compare paired scores.")
        else:
            st.dataframe(summary, hide_index=True, width="stretch")
        budgets = sorted(data.budget.unique(), reverse=True)
        budget = st.selectbox("Accuracy at label budget", budgets, key="heads_budget")
        detail = data[data.budget.eq(budget)].copy()
        detail["method"] = detail.method.map(ACQUISITIONS)
        columns = ["method","fitted_count",*dict.fromkeys([*chosen,ref])]
        if "classes_seen" in detail:
            columns.insert(2, "classes_seen")
        if "npc_linear" in detail and detail.npc_linear.notna().any():
            columns.append("npc_linear")
        st.dataframe(detail[columns].rename(columns={"method":"Acquisition","fitted_count":"Labels used",
                     "classes_seen":"Classes seen","npc_linear":"Original NPC linear",**HEADS}).round(2), hide_index=True, width="stretch")
    st.download_button("Download matched scores", data.to_csv(index=False), file_name=f"{bank}_{case}_classifiers.csv",
                       mime="text/csv", key="heads_csv")
