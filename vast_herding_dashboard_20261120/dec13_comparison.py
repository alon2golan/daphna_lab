"""Four acquisition experiments paired with native references."""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vast_herding_dashboard_20261120.dec12_comparison import CASES, condition_name

STYLE = {
    "cross_pc": ("Shared Prototype Regret", "#009F79", "circle"),
    "joint_pc": ("Shared adjusted margin", "#F48818", "diamond"),
    "regret_pc": ("Prototype Regret", "#478CF8", "square"),
    "two_masks": ("Two-mask NPC", "#CE59BD", "triangle-up"),
    "maxherding": ("MaxHerding", "#999DA5", "circle-open"),
    "probcover": ("ProbCover", "#24BED1", "cross"),
    "uherding": ("U-Herding · full pool", "#A88BF7", "triangle-down"),
    "released_uherding": ("U-Herding · released", "#B49C31", "star"),
    "npc": ("Netta’s NPC", "#ED5353", "x"),
}
CANDIDATES = list(STYLE)[:4]
BANKS = {"CIFAR-100":{"byol":"BYOL","simclr":"SimCLR"},"ImageNet50":{"imagenet50":"BYOL"}}


def pseudocode():
    st.markdown(r"""
### What changes in each batch?

Start with zero labels. Each image is a unit feature vector $z_i$. A candidate $i$ covers the training images in its ball $B_i$ of radius $\delta$, including itself. An image $j$ that can be covered is called a target.

| Method | Reference | Vote of an uncovered target |
|---|---|---|
| Prototype Regret | ProbCover | $R_j$ |
| Shared Prototype Regret | ProbCover | $S_j R_j$ |
| Shared adjusted margin | ProbCover | $S_j u_j$ |
| Two-mask NPC | Netta’s NPC | average of two uncovered indicators |

#### 1 · The three ProbCover variants

1. **First batch.** Use plain ProbCover. Every uncovered target gets one vote. Select the image covering the most new targets, mark its ball covered immediately, and repeat until 100 images have been selected. Obtain their labels once.
2. **Class probabilities.** At the start of each later batch, fit U-Herding’s calibrated acquisition MLP on the labels available to this method. Write $p_j(c)$ for its probability that target $j$ belongs to class $c$. Let $N_j$ be the 13 closest other eligible training images by cosine, regardless of the ball radius.
3. **Compute the vote** using the ingredients below. Freeze it for 100 selections.
4. **Choose images.** Let $U$ be the targets outside the balls of all images selected so far. Repeat 100 times
$$i^*=\arg\max_{i\text{ available}}\sum_{j\in B_i\cap U}\omega_j,\qquad U\leftarrow U\setminus B_{i^*}.$$
   Remove each selected candidate immediately. Use ordinary counts if every remaining gain vanishes. Get the 100 labels together. Keep every label, evaluate, and repeat up to 1,400.

**Shared coverage $S_j$.** Let $I_j$ be the available centers whose balls would newly cover $j$. Use an empty set for a covered target.
$$S_j=\frac1{13}\sum_{t\in N_j}\frac{|I_j\cap I_t|}{|I_j|}.$$
Use zero if $I_j$ is empty. This measures how often covering $j$ also helps its neighbors. With two illustrative neighbors sharing one and two of two possible centers, $S_j=(1/2+2/2)/2=0.75$.

**Prototype regret $R_j$.** Use the unlabeled training geometry to estimate the covariance of each image's difference from its neighbors' mean. Rescale the centered features and normalize to unit length.
$$C=\operatorname{Cov}_i\left(z_i-\frac1{13}\sum_{t\in N_i}z_t\right),\qquad h_i=\operatorname{unit}(C^{-1/4}(z_i-\bar z)).$$
Floor eigenvalues at $10^{-6}$ times their mean. For each observed class, normalize the sum of its labeled $h_i$ vectors. Predict each training image's class by the closest such prototype in cosine similarity. Let $q_j(c)$ be the fraction of $N_j$ predicted as class $c$.
$$R_j=\max_c q_j(c)-\sum_c p_j(c)q_j(c).$$
This is the extra disagreement with the neighbors compared with always choosing their most frequent class. If $q=(0.8,0.2)$ and $p=(0.3,0.7)$, then $R=0.8-0.38=0.42$. **Prototype Regret** gives 0.42 votes. **Shared Prototype Regret** gives $0.75(0.42)=0.315$.

**Adjusted margin $u_j$.** Sort the classifier probabilities from highest to lowest and subtract the average of the remaining classes from the top two.
$$r=\operatorname{mean}(p_3,\dots,p_C),\qquad u_j=\frac{2(p_2-r)}{p_1+p_2-2r}.$$
Use 1 for a complete tie. With $(0.6,0.3,0.05,0.05)$ the uncertainty is 0.625. **Shared adjusted margin** gives $0.75(0.625)\approx0.469$ votes. It favors targets with two plausible classes that also share coverage.

#### 2 · Two-mask NPC

1. Netta’s NPC already runs two AUM filters. Each estimates label reliability using the observed class score minus the highest competing score across training. Let $E$ and $I$ be the sets of labeled images retained by the outer and inner filters. Both start empty.
2. Define $O(j,M)=1$ if no image retained in $M$ covers target $j$, and 0 otherwise. **Original NPC** uses $O(j,E)$. **Two-mask NPC** changes only this vote.
$$\omega_j=\tfrac12[O(j,E)+O(j,I)].$$
   If only the inner filter keeps a nearby center, the vote drops from 1 to 0.5. If neither covers the target it stays 1.
3. Sum these votes in each candidate ball at radius 0.65. Choose the largest sum with NPC’s original tie breaking. Zero the votes in the selected ball for the rest of the batch. After 100 picks, obtain labels once, repeat both AUM fits and evaluate with NPC’s original 500-epoch classifier using $E$.

**Evaluation.** The three ProbCover variants use the same 300-epoch MLP as plain ProbCover. Prototypes only guide selection. The second chart uses cosine 1NN on all labeled images for every method, including NPC. Test labels stay clean.
""")


def panel(rows, metric, selected, delta, tables):
    raw=rows.pivot(index="budget",columns="method",values=metric).sort_index()
    scores=raw.sub(raw.maxherding,axis=0).round(6) if delta else raw
    show=[m for m in selected if m in raw and raw[m].notna().any()]
    missing=[STYLE[m][0] for m in selected if m not in show]
    partial=[f"{STYLE[m][0]} ({raw[m].count()}/{len(raw)})" for m in show if raw[m].count()<len(raw)]
    st.subheader("Original classifiers" if metric=="mlp" else "1NN · all labeled images")
    if missing:
        st.caption("No measurements here for " + ", ".join(missing))
    if partial:
        st.caption("Partial budget coverage · " + " · ".join(partial))
    if not show:
        return
    if tables:
        table=scores[show].rename(columns={m:STYLE[m][0] for m in show}).rename_axis("Labels")
        st.dataframe(table.round(2),width="stretch",height="content")
        return
    fig=go.Figure()
    for m in show:
        name,color,symbol=STYLE[m]
        points=scores[m].dropna()
        unit=" pp" if delta else "%"
        fig.add_scatter(x=points.index,y=points,name=name,mode="lines+markers",
                        line=dict(color=color,width=3 if m in CANDIDATES else 2),
                        marker=dict(symbol=symbol,size=7),
                        hovertemplate="%{y:.2f}"+unit+"<extra>"+name+"</extra>")
    fig.update_layout(height=480,hovermode="x unified",xaxis_title="Labeled images",
                      xaxis=dict(tick0=200,dtick=200),yaxis_title="Gain over MaxHerding (pp)" if delta else "Test accuracy (%)",
                      yaxis=dict(zeroline=delta,zerolinecolor="#999DA5",rangemode="tozero" if delta else "normal"),
                      legend=dict(orientation="h",y=-.20,entrywidth=235),margin=dict(l=12,r=14,t=15,b=20))
    st.plotly_chart(fig,width="stretch",key="four_"+metric)


def page():
    st.title("4 methods 13.12")
    view=st.segmented_control("View",["Accuracy","Accuracy vs. MaxHerding","Transfer","ProbCover radius","Pseudocode"],
                               default="Accuracy",selection_mode="single",key="four_view")
    if view=="Transfer":
        from vast_herding_dashboard_20261120.dec13_transfer import panel as transfer_panel
        transfer_panel()
        return
    if view=="ProbCover radius":
        from vast_herding_dashboard_20261120.dec13_radius import panel as radius_panel
        radius_panel()
        return
    if view=="Pseudocode":
        pseudocode()
        return
    d=pd.read_csv(Path(__file__).with_name("dec13_scores.csv"))
    a,b,c=st.columns(3)
    dataset=a.selectbox("Dataset",list(BANKS),key="four_dataset")
    banks=BANKS[dataset]
    bank=b.selectbox("Features",list(banks),format_func=banks.get,key="four_bank_"+dataset)
    case=c.selectbox("Label condition",[x for x in CASES if x!="cifar100n" or bank!="imagenet50"],
                     format_func=condition_name,key="four_case_"+dataset)
    a,b=st.columns(2)
    tables=a.radio("Presentation",["Figures","Scoreboard"],horizontal=True,key="four_display")=="Scoreboard"
    tuned=b.toggle("Exploratory ProbCover radius",key="four_tuned")
    mode="exploratory" if tuned else "original"
    radius={"byol":.60,"simclr":.65,"imagenet50":.85}[bank] if tuned else .65
    if tuned:
        st.warning(f"ProbCover and its variants use radius {radius:.2f}, chosen using clean test 1NN. Exploratory results only. NPC stays at 0.65.")
    rows=d[(d.bank==bank)&(d.condition==case)&(d["mode"]==mode)]
    chosen=st.multiselect("Methods",list(STYLE),default=list(STYLE),format_func=lambda m: STYLE[m][0],key="four_methods")
    delta=view=="Accuracy vs. MaxHerding"
    if delta:
        st.caption("MaxHerding is zero at each budget. Positive values are gains in percentage points.")
    st.caption(f"Seed 0 · ProbCover radius {radius:.2f} · NPC uses its own 500-epoch classifier after AUM filtering. Other methods use the same 300-epoch MLP. Markers show measured budgets.")
    if not chosen:
        st.info("Choose at least one method.")
        return
    if not rows.method.isin(CANDIDATES).any():
        st.info("Only references were measured for this combination.")
    for metric in ("mlp","one_nn"):
        panel(rows,metric,chosen,delta,tables)
