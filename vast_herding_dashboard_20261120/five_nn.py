"""Compare inference rules within an acquisition or compare selectors with 5NN fixed."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.classifier_comparison import CASES, SOURCE

ROOT = Path(__file__).resolve().parents[1] / "matched_research/omega_search"
BANKS = {"byol":"CIFAR-100 · BYOL", "simclr":"CIFAR-100 · SimCLR", "imagenet50":"ImageNet50 · BYOL"}
SELECTORS = {
    "maxherding":"MaxHerding", "probcover":"ProbCover",
    "uncovered_support":"MaxHerding + ProbCover", "radius_count":"ProbCover + ProbCover",
    "uherding":"U-Herding", "npc":"Netta’s NPC",
}
COLORS = dict(zip(SELECTORS, ["#848995", "#BD7610", "#1478D1", "#058D68", "#9C4CCA", "#DE4657"]))
HEADS = {"five_nn":"5NN", "one_nn":"1NN", "mlp":"MLP"}
COLORS.update(five_nn="#E44364", one_nn="#2683D6", mlp="#079474")
KEYS = ["method", "condition", "budget", "membership_key"]


def measurements(bank):
    data = pd.read_csv(ROOT / "five_nn_20261215" / f"{bank}.csv")
    if bank == "imagenet50":
        # Fetch the latest paired MLP scores independently of the frozen 5NN results.
        fits = pd.read_csv(ROOT / "cov085_20261215/basic.csv")
        data = data.drop(columns="mlp").merge(fits[KEYS+["mlp"]], on=KEYS, how="left",
                                             validate="1:1", indicator=True)
        if not data["_merge"].eq("both").all():
            raise ValueError("ImageNet50 labeled-set mismatch")
        data = data.drop(columns="_merge")
    archive = pd.read_csv(SOURCE)
    extra = archive[(archive.bank==bank) & archive.method.isin(["uherding","npc"])]
    rows = pd.concat([data, extra[data.columns]], ignore_index=True)
    assert rows.bank.eq(bank).all() and rows.seed.eq(0).all()
    assert rows.groupby("condition").annotation_sha256.nunique().eq(1).all()
    assert not rows.duplicated(KEYS[:3]).any()
    assert rows.five_nn.isna().equals(rows.fitted_count.lt(5))
    return rows.sort_values("budget")


def paired_summary(data, ref):
    pairs = data.dropna(subset=["five_nn",ref]).copy()
    pairs["gain"] = (pairs.five_nn - pairs[ref]).round(6)
    rows = []
    for key, name in SELECTORS.items():
        g = pairs[pairs.method==key]
        if len(g):
            rows.append({"Acquisition":name, "5NN (%)":g.five_nn.mean(), HEADS[ref]+" (%)":g[ref].mean(),
                         "Mean gain (pp)":g.gain.mean(), "Wins":f"{g.gain.gt(0).sum()}/{len(g)}",
                         "Ties":int(g.gain.eq(0).sum())})
    return pd.DataFrame(rows).round(2)


def chart(lines, delta, end):
    fig=go.Figure()
    for key, name, x, y in lines:
        if not y.notna().any():
            continue
        fig.add_scatter(x=x, y=y, name=name, mode="lines+markers", connectgaps=False,
                        marker=dict(size=6), line=dict(color=COLORS[key],width=3 if key=="five_nn" else 2.2),
                        hovertemplate="%{y:+.2f} pp<extra></extra>" if delta else "%{y:.2f}%<extra></extra>")
    if delta:
        fig.add_hline(y=0, line_color="#868B97", line_width=1.5)
    fig.update_layout(height=465, hovermode="x unified", margin=dict(t=14,l=10,r=10,b=12),
                      legend=dict(orientation="h",y=-.16), hoverlabel=dict(namelength=-1))
    fig.update_xaxes(title_text="Label budget", tickvals=list(range(200,end+1,200)),range=[75,end+25])
    fig.update_yaxes(title_text="5NN gain (pp)" if delta else "Test accuracy",
                     ticksuffix="" if delta else "%",zeroline=False)
    return fig


def page():
    st.title("5NN")
    st.caption("Compare classifiers on the same labeled images, or hold 5NN fixed and compare how those images were selected.")
    views = ["Accuracy", "5NN only", "Gain vs. 1NN", "Gain vs. MLP", "Pseudocode"]
    view=st.segmented_control("View",views,default=views[0],key="five_view") or views[0]
    if view=="Pseudocode":
        st.markdown(r"""
### Five nearest neighbors

1. **Keep the labeled images fixed.** Use their observed labels. For NPC, use the images retained by AUM.
2. **Compare a test image with each labeled image.** Normalize the feature vectors to length one. The dot product measures cosine similarity.
$$s_i=z_x^\top z_i$$
3. **Take the five most similar images.** Call their indices $N_5(x)$. Equal similarities keep the original order.
4. **Give each image one vote.** Choose the most frequent class. If classes tie, choose the tied class whose closest image comes first.
$$V_c=\sum_{i\in N_5(x)}\mathbf 1\{y_i=c\},\qquad \hat y=\arg\max_c V_c$$
5. **Evaluate** on the clean test labels. Repeat at each budget. With fewer than five retained images, 5NN is unavailable.

**Example**
Nearest first, the five labels are dog, cat, cat, dog, cat. **1NN predicts dog** from the closest image. **5NN predicts cat** by three votes to two.

This changes only the final prediction. A single noisy neighbor can lose the vote. With few labels, the extra neighbors may come from another class.
""")
        return
    col1,col2,col3=st.columns([3,3,2])
    bank=col1.selectbox("Dataset and features", list(BANKS), format_func=BANKS.get,key="five_bank")
    data=measurements(bank)
    condition=col2.selectbox("Noise condition",[k for k in CASES if k in set(data.condition)],
                             format_func=CASES.get,key="five_noise")
    end=col3.selectbox("Label budgets",[1400,2000],format_func=lambda v:f"100–{v:,}",key="five_end")
    block=data[(data.condition==condition)&(data.budget<=end)]
    if view=="Accuracy":
        method=st.selectbox("Acquisition",list(SELECTORS),format_func=SELECTORS.get,key="five_method")
        shown=block[block.method==method]
        lines=[(key, title, shown.budget, shown[key]) for key,title in HEADS.items()]
    else:
        methods=st.multiselect("Acquisition methods",list(SELECTORS),default=list(SELECTORS)[:4],
                               format_func=SELECTORS.get,key="five_methods")
        if not methods:
            st.info("Choose an acquisition method.")
            return
        shown=block[block.method.isin(methods)]
        lines=[]
        for m in methods:
            g=shown[shown.method==m]
            y=g.five_nn
            if view.startswith("Gain"):
                y=(y-g["mlp" if view=="Gain vs. MLP" else "one_nn"]).round(6)
            lines.append((m,SELECTORS[m],g.budget,y))
    if bank=="imagenet50" and set(shown.method)&{"probcover","radius_count","uncovered_support"}:
        st.caption("ImageNet50 · radius 0.85 was chosen on clean test results. Treat these comparisons as exploratory.")
    if "npc" in set(shown.method):
        st.caption("NPC uses radius 0.65. All classifiers use the same AUM-retained subset. MLP is a separate evaluation on that subset. Missing 5NN scores mean fewer than five labels remained.")
    if shown.mlp.isna().any() and view in ("Accuracy","Gain vs. MLP"):
        st.caption(f"MLP results available for {shown.mlp.count()}/{len(shown)} checkpoints. Missing values are left blank.")
    curves, scores=st.tabs(["Learning curves","Scorecard"])
    with curves:
        if any(y.notna().any() for _,_,_,y in lines):
            st.plotly_chart(chart(lines,view.startswith("Gain"),end),width="stretch",key="five_curve")
        else:
            st.info("No paired results available yet for this selection.")
        with st.expander("Accuracy at each budget"):
            table=shown[["method","budget","fitted_count",*HEADS]].copy()
            table.method=table.method.map(SELECTORS)
            st.dataframe(table.rename(columns={"method":"Acquisition","budget":"Budget",
                         "fitted_count":"Labels used",**HEADS}).round(2),hide_index=True,width="stretch")
    with scores:
        st.caption("All acquisition methods for the selected noise and budgets. Wins require a strict gain on the same labeled images. Each row uses only budgets with both scores.")
        for ref in ("one_nn","mlp"):
            st.subheader("5NN vs. "+HEADS[ref])
            summary=paired_summary(block,ref)
            if len(summary):
                st.dataframe(summary,hide_index=True,width="stretch")
            else:
                st.info("No paired scores available yet.")
