"""Inspect one acquisition weight across matched parents and feature banks."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.dec12_comparison import CASES,condition_name

FAMILIES={
    "cross":("Shared Prototype Regret",r"S_j R_j"),
    "regret":("Prototype Regret",r"R_j"),
    "joint":("Shared adjusted margin",r"S_j u_j"),
    "rawjoint":("Shared margin",r"S_j (1-p_1+p_2)"),
    "either":("Adjusted Gini",r"g_j=u_j(2-u_j)"),
    "sharedgini":("Shared adjusted Gini",r"S_j g_j"),
    "own":("Shared regret including self",r"(1+13 S_j)R_j/14"),
    "direct":("Direct uncertainty + shared regret",r"(u_j+13 S_j R_j)/14"),
    "blend":("Uncertainty when coverage is unshared",r"S_j R_j+(1-S_j)g_j/2"),
}
METHODS={"probcover":"ProbCover","maxherding":"MaxHerding","released_uherding":"U-Herding · released"}
BANK={"byol":"CIFAR-100 · BYOL","simclr":"CIFAR-100 · SimCLR","imagenet50":"ImageNet50 · BYOL",
      "barlow":"CIFAR-100 · Barlow Twins","moco":"CIFAR-100 · MoCo v2+"}
COLOR={"byol":"#10AE88","simclr":"#E68319","imagenet50":"#7088F4","barlow":"#D44989","moco":"#17BBD0"}
REF={"parent_accuracy":"Matched parent","best_three":"Best of 3","best_four":"Best of 3 + released U","best_eight":"Best of 8"}
STUDY={"Original":"Main comparison","Purity":"ProbCover · purity radius","Test-tuned":"ProbCover · test-tuned radius",
       "Repeat mean":"New selection · mean of seeds 0–2",
       **{f"Repeat {n}":f"New selection · seed {n}" for n in range(3)},
       **{f"Refit {n}":f"Matched MLP refit · seed {n}" for n in range(3)}}


def scoreboard(d):
    rows=[]
    for bank in BANK:
        for parent,label in METHODS.items():
            g=d[d.bank.eq(bank)&d.parent.eq(parent)]
            if not len(g): continue
            v=g.gain
            if parent=="probcover":
                label+=f" · {g.radius.iloc[0]:.2f}"
            rows.append({"Dataset and features":BANK[bank],"Parent":label,"Wins":f"{int(v.gt(0).sum())}/{len(v)}",
                         "Ties":int(v.eq(0).sum()),"Losses":int(v.lt(0).sum()),
                         "Mean gain (pp)":float(Decimal(f"{v.mean():.9f}").quantize(Decimal(".01"),rounding=ROUND_HALF_UP))})
    return pd.DataFrame(rows)


def panel():
    d=pd.read_csv(Path(__file__).with_name("dec13_transfer.csv"))
    st.subheader("Does the same weight improve each method?")
    a,b,c=st.columns(3)
    f=a.selectbox("Target weight",[k for k in FAMILIES if k in set(d.family)],
                  format_func=lambda k:FAMILIES[k][0],key="transfer_family")
    x=d[d.family.eq(f)]
    mode=b.selectbox("Experiment",[k for k in STUDY if k in set(x.study)],
                     format_func=STUDY.get,key="transfer_study")
    x=x[x.study.eq(mode)]
    case=c.selectbox("Label condition",[k for k in CASES if k in set(x.condition)],format_func=condition_name,key="transfer_case")
    x=x[x.condition.eq(case)]
    ref_names=dict(REF)
    if mode=="Test-tuned":
        ref_names["best_eight"]="Best of 8 + test-tuned ProbCover"
    ref=st.radio("Compare against",[k for k in REF if x[k].notna().any()],format_func=ref_names.get,
                 horizontal=True,key="transfer_ref")
    if mode=="Test-tuned":
        st.warning("The radius was chosen on clean test 1NN. This comparison is exploratory.")
    elif mode=="Purity":
        st.caption("The largest training radius meeting the 95% pseudo-label purity threshold is used in both arms.")
    elif mode.startswith("Refit"):
        st.caption("Candidates and controls were retrained together at 100, 300, 700 and 1,100 labels. The labeled sets stay fixed across classifier seeds.")
    elif mode.startswith("Repeat"):
        st.caption("Seeds 1 and 2 rerun acquisition and evaluation. Seed 0 uses the original selections and a fresh evaluation. MaxHerding and ProbCover select deterministically. Every pair uses the same split and label vector.")
        if mode=="Repeat mean":
            st.caption("Only complete three-seed comparisons appear. Each budget counts once. The strongest reference is determined separately for each seed before averaging the gains.")
    if ref=="parent_accuracy":
        st.caption("Each row compares a method with the original selector named in that row. A win means the new weight improved that selector.")
    else:
        caption="The reference is the highest accuracy at each budget among MaxHerding, full-pool U-Herding and ProbCover."
        if ref!="best_eight" and mode in ("Test-tuned","Purity"):
            caption+=" ProbCover uses the radius shown in each row."
        if ref=="best_four":
            caption+=" The released adaptive U-Herding implementation also competes."
        if ref=="best_eight":
            caption+=" This includes ProbCover at 0.65, plus released U-Herding, purity-calibrated ProbCover, TypiClust, NPC and weighted NPC."
            if mode=="Test-tuned":
                caption+=" The test-tuned ProbCover control also competes."
        st.caption(caption)
    if x[ref].isna().any():
        st.caption("Only setups with a complete reference panel at the measured budget are shown.")
    x=x.dropna(subset=[ref]).copy()
    x["gain"]=(x.accuracy-x[ref]).round(6)
    st.dataframe(scoreboard(x),width="stretch",height="content",hide_index=True,
                 column_config={"Mean gain (pp)":st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Each row counts measured budgets only. The first 100 labels are shared within each parent. The main comparison uses one acquisition seed and the original 300-epoch MLP. A full curve has 14 budgets.")
    if mode=="Original" and (x.bank.eq("imagenet50")&x.parent.eq("probcover")).any():
        st.caption("ImageNet50 has many isolated images at radius 0.65. A gain over this ProbCover control can coexist with a loss to U-Herding.")
    for parent,label in METHODS.items():
        group=x[x.parent.eq(parent)]
        if group.empty:continue
        fig=go.Figure()
        for bank,name in BANK.items():
            t=group[group.bank.eq(bank)].sort_values("budget")
            if not len(t):continue
            fig.add_scatter(x=t.budget,y=t.gain,name=name,mode="lines+markers",line=dict(color=COLOR[bank],width=3),
                            customdata=t[["accuracy",ref]].values,
                            hovertemplate="%{y:+.2f} pp · %{customdata[0]:.2f}% vs %{customdata[1]:.2f}%<extra>"+name+"</extra>")
        fig.update_layout(height=325,margin=dict(l=12,r=14,t=12,b=12),legend=dict(orientation="h",y=-.25),
                          xaxis=dict(title="Labeled images",tick0=200,dtick=200,range=[65,1435]),
                          yaxis=dict(title="Accuracy gain (pp)",zeroline=True,zerolinecolor="#979DA5",rangemode="tozero"),
                          hovermode="x unified")
        st.markdown(f"**{label} with {FAMILIES[f][0]}**")
        st.plotly_chart(fig,width="stretch",key="transfer_"+parent)
    with st.expander("How the same weight changes selection"):
        st.markdown(r"At each pick, add up the weighted coverage improvements. Write $C_j$ for the highest similarity already achieved for target $j$.")
        st.latex(r"i^*=\arg\max_i\sum_j\omega_j\,[K_{ij}-C_j]_+,\qquad \omega_j="+FAMILIES[f][1])
        st.markdown(r"""
ProbCover uses a 0 or 1 radius test. MaxHerding uses $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ on unit features. Both parents use $\omega_j=1$. Released U-Herding uses a sampled candidate pool, adaptive bandwidth and its classifier margin. Only the target weight changes in each comparison.

1. Select the parent's original first 100 images. Get their labels once. At the start of each later batch, set $C_j=\max_{\ell\in L}K_{\ell j}$ for the labeled set $L$.
2. For each target $j$, let $N_j$ contain its 13 nearest other images in the selector's pool. Sum over available centers $i$. The fraction of possible improvements to $j$ that would also help a neighbor at the same threshold is

$$S_j=\frac{\sum_{t\in N_j}\sum_i[\min(K_{ij},K_{it})-\max(C_j,C_t)]_+}{13\sum_i[K_{ij}-C_j]_+}.$$

Use zero for an empty denominator. If the whole vector is zero, set all sharing factors to one. With binary balls this counts shared new coverage. With MaxHerding, a center that improves $j$ from 0.4 to 0.8 and a neighbor from 0.6 to 0.9 shares 0.2 out of 0.4 for that pair.

3. Let $p_j$ be the classifier probabilities and $q_j$ the class frequencies of the 13 neighbors' prototype predictions. Write $p_1,p_2$ for the top two probabilities and $r$ for the mean of the rest. Compute the ingredients needed by the selected weight.

$$R_j=\max_c q_j(c)-\sum_c p_j(c)q_j(c),\qquad u_j=\frac{2(p_2-r)}{p_1+p_2-2r},\qquad g_j=u_j(2-u_j).$$

Use $u_j=1$ for a uniform posterior. **Pseudocode** shows how to compute the prototypes.

4. Freeze the votes for 100 picks. After each pick update $C_j\leftarrow\max(C_j,K_{i^*j})$ and remove the selected image from the candidates. Obtain all 100 labels together. Keep every label and evaluate with the parent's classifier. Repeat to 1,400.
""")
