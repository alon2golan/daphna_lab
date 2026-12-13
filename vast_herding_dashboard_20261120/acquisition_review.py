"""A common view of full and incomplete paired acquisition curves."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.dec12_comparison import CASES,condition_name
from vast_herding_dashboard_20261120.dec13_transfer import FAMILIES
from vast_herding_dashboard_20261120.dec13_radius import display

DATA=Path(__file__).with_name("acquisition_review.csv")
BANKS={"byol":"CIFAR-100 · BYOL","simclr":"CIFAR-100 · SimCLR","imagenet50":"ImageNet50 · BYOL"}
RADIUS={"byol":.65,"simclr":.65,"imagenet50":.85}
REFS={"maxherding":"MaxHerding","uherding":"U-Herding · full pool","probcover":"ProbCover · tuned",
      "released_uherding":"U-Herding · released","npc_original":"Netta’s NPC",
      "weighted_npc_original":"Weighted NPC","typiclust":"TypiClust"}
PARENT={"max":"MaxHerding","pc":"ProbCover","release":"Released U"}
SPECIAL={"margin":"Classifier margin","shared":"Shared coverage","delegate":"Delegated coverage"}
FOCUS=["cross_pc","cross_max","regret_max","regret_pc","joint_pc","sharedgini_pc","adjusted_max",
       "either_release","rest_release","adjusted_release","crossfit_max","crossfit_release","crossfit_pc"]
COLORS={"maxherding":"#979DA5","uherding":"#AA6ADF","probcover":"#00BBD5","released_uherding":"#B89524",
        "npc_original":"#E15858","weighted_npc_original":"#8D99FD","typiclust":"#D88557",
        "cross_pc":"#04AC73","cross_max":"#FF881A","regret_pc":"#407FFF","joint_pc":"#D84A8A",
        "rest_release":"#67B63D","adjusted_max":"#7764FC","either_release":"#EF6E45"}
SEEDS={"fresh":"Mean of seeds 1–2","pilot":"Pilot · seed 0","one":"Seed 1","two":"Seed 2",
       "three":"Confirmation · seed 3","pooled":"Mean of seeds 1–3"}
VIEWS=["Accuracy","Accuracy vs. MaxHerding","Summary","Pseudocode"]


def label(method):
    if method in REFS:return REFS[method]
    f,k=method.rsplit("_",1)
    name=SPECIAL[f] if f in SPECIAL else FAMILIES[f][0]
    return PARENT[k]+" + "+name


def slice_scores(raw,mode,case):
    seeds={"fresh":[1,2],"pilot":[0],"one":[1],"two":[2],"three":[3],"pooled":[1,2,3]}[mode]
    d=raw[raw.seed.isin(seeds)&raw.condition.eq(case)]
    keys=["bank","method","parent","budget"]
    values=["mlp","one_nn","parent_pp","best_four_pp","wider_pp","changed"]
    if mode=="three":values+=["low_pp","high_pp"]
    g=d.groupby(keys)
    v=g[values].mean().round(6)
    v=v[g.seed.nunique().eq(len(seeds))].reset_index()
    return v


def stat(diff):
    x=diff.dropna().round(6)
    if x.empty:return "—"
    return f"{x.gt(0).sum()}/{len(x)} ({display(x.mean()):+.2f})"


def summary_table(data,full=True):
    rows=[]
    for bank,name in BANKS.items():
        subset=data[(data.bank==bank)&~data.method.isin(REFS)]
        for method,g in subset.groupby("method"):
            if full and len(g)!=14:continue
            rows.append({"Setup":name,"Method":label(method),"vs parent":stat(g.parent_pp),
                         "vs best of 4":stat(g.best_four_pp),"vs wider panel":stat(g.wider_pp),
                         "n":len(g),"order":-g.best_four_pp.mean()})
    if not rows:return pd.DataFrame()
    result=pd.DataFrame(rows).sort_values(["Setup","n","order"],ascending=[True,False,True])
    if result["vs wider panel"].eq("—").all():result=result.drop(columns="vs wider panel")
    return result.drop(columns=["order","n"])


def diagnostics(data):
    rows=[]
    for b,bank in BANKS.items():
        d=data[data.bank.eq(b)]
        for m in ("cross_pc","cross_max"):
            g=d[d.method.eq(m)].set_index("budget").sort_index()
            if len(g)!=14 or g.changed.isna().any():continue
            name=g.parent.iloc[0]
            ref=d[d.method.eq(name)].set_index("budget").sort_index()
            assert ref.index.equals(g.index)
            rows.append({"Dataset and features":bank,"Selector":REFS[name],
                "Different images at 1,400":round(g.at[1400,"changed"],1),
                "MLP · 100–400":stat(g.parent_pp.loc[:400]),
                "MLP · 500–1,400":stat(g.parent_pp.loc[500:]),
                "1NN · all budgets":stat(g.one_nn-ref.one_nn)})
    return pd.DataFrame(rows)


def sharing_comparison(data):
    rows=[]
    for b,bank in BANKS.items():
        d=data[data.bank.eq(b)]
        for tag in ("pc","max"):
            a,z=(d[d.method.eq(f+"_"+tag)].set_index("budget").sort_index()
                 for f in ("cross","regret"))
            if len(a)!=14 or not a.index.equals(z.index):continue
            rows.append({"Dataset and features":bank,"Selector":PARENT[tag],
                         "Regret vs parent":stat(z.parent_pp),
                         "Shared vs parent":stat(a.parent_pp),
                         "Shared vs regret":stat(a.mlp-z.mlp)})
    return pd.DataFrame(rows)


def overview(data,mode):
    st.subheader("Does the weight improve both selectors?")
    if mode in ("pooled","three","fresh") and data.bank.nunique()==3:
        pairs=data[data.method.isin(["cross_pc","cross_max"])]
        groups=pairs.groupby(["bank","method"])
        if groups.ngroups==6 and groups.budget.size().eq(14).all():
            direct=sum(g.parent_pp.gt(0).sum()>=8 and g.parent_pp.mean()>=.5-1e-7 for _,g in groups)
            strong=sum(g.best_four_pp.gt(0).sum()>=12 and g.best_four_pp.mean()>=.5-1e-7 for _,g in groups)
            st.markdown(f"**{direct}/6** comparisons pass the parent check. **{strong}/6** pass the stronger four-reference check.")
            st.caption("Each comparison uses one selector and one dataset with one encoder. Both checks require a mean gain of at least 0.50 points. The parent check requires 8 wins in 14 budgets. The stronger check requires 12 wins over the best reference at each budget.")
    st.caption("Strict wins / measured budgets (mean gain in percentage points). Each first batch of 100 is identical to its parent and counts as a tie.")
    rows=[]
    for b,bank in BANKS.items():
        v=data[data.bank.eq(b)]
        if v.empty:continue
        row={"Dataset and features":bank,"Radius":f"{RADIUS[b]:.2f}"}
        for m,c in [("cross_pc","ProbCover"),("cross_max","MaxHerding")]:
            g=v[v.method.eq(m)]
            row[c+" gain"]=stat(g.parent_pp)
            row[c+" version vs best of 4"]=stat(g.best_four_pp)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch",height="content")
    st.caption("Both versions use Shared Prototype Regret. Read each pair of columns together. The first compares to the named method alone. The second compares to the strongest of four. A dash means no paired measurement.")
    if mode=="three":
        with st.expander("How much do the gains vary across test images?"):
            details=[]
            for (b,m),g in data[data.low_pp.notna()].groupby(["bank","method"]):
                lo,hi=g.low_pp.iloc[0],g.high_pp.iloc[0]
                details.append({"Dataset and features":BANKS[b],"Method":label(m),
                     "Mean gain vs parent (pp)":display(g.parent_pp.mean()),
                     "95% interval (pp)":f"{display(lo):+.2f} to {display(hi):+.2f}"})
            st.dataframe(pd.DataFrame(details),hide_index=True,width="stretch",height="content")
            st.caption("Each resample keeps the same test image together across all 14 budgets and both methods. The interval uses 10,000 paired bootstrap draws. It omits variation from training, the choice of methods and radius tuning.")
    detail=diagnostics(data)
    if not detail.empty:
        with st.expander("Which images changed and does the gain carry over to 1NN?"):
            st.dataframe(detail,hide_index=True,width="stretch",height="content")
            st.caption("Different images counts selected IDs absent from the parent’s equally sized set. A change of order alone counts as zero. Each evaluator scores exactly the same selected images. Both compare to their own parent. The split at 400 labels is exploratory.")
    simple=sharing_comparison(data)
    if not simple.empty:
        with st.expander("Does adding shared coverage help?"):
            st.latex(r"\omega_j=1\quad\longrightarrow\quad R_j\quad\longrightarrow\quad S_j R_j")
            st.dataframe(simple,hide_index=True,width="stretch",height="content")
            st.caption("The last column compares the shared weight directly with plain prototype regret. A negative mean favors dropping the sharing calculation. Only complete paired curves appear.")
    elif mode in ("pooled","three"):
        st.caption("To isolate the effect of shared coverage, choose Mean of seeds 1–2 and open Does adding shared coverage help?")
    st.subheader("Which methods beat the strongest reference?")
    partial=st.toggle("Include incomplete curves",value=False,key="review_partial")
    result=summary_table(data,not partial)
    if result.empty:st.info("No complete curve here yet. Use the toggle to inspect measured checkpoints.")
    else:st.dataframe(result,hide_index=True,width="stretch",height=min(760,39+35*len(result)))
    st.markdown("**Best of 4** takes the highest accuracy of MaxHerding, full-pool classifier U-Herding, tuned ProbCover and the authors’ released U-Herding at each budget and seed.")
    if mode=="pilot":
        st.caption("The wider panel also includes original and weighted NPC, TypiClust, and the archived and purity-calibrated ProbCover graphs. NPC uses its own classifier. A gain over this panel is still exploratory.")
    st.caption("The screening target is at least 12 strictly positive budgets out of 14 and at least +0.50 points on each of the three setups, repeated with new seeds. Nested budgets share labeled images. A single pilot is insufficient for a SOTA claim.")


def charts(data,mode,delta):
    names=[b for b in BANKS if b in set(data.bank)]
    bank=st.selectbox("Dataset and features",names,format_func=BANKS.get,key="review_bank")
    d=data[data.bank.eq(bank)]
    controls=st.radio("Presentation",["Figures","Scoreboard"],horizontal=True,key="review_show")
    methods=list(dict.fromkeys([*REFS,*FOCUS,*sorted(set(data.method))]))
    available=set(d.method)
    options=[m for m in methods if m in available]
    default=[m for m in [*list(REFS)[:5],"cross_pc","cross_max","regret_max","regret_pc","rest_release"] if m in available]
    # The selection persists through condition changes, including unavailable arms.
    remembered=st.session_state.get("review_saved",default)
    initial=[m for m in remembered if m in available]
    def remember():
        hidden=[m for m in st.session_state.get("review_saved",[]) if m not in available]
        st.session_state.review_saved=hidden+st.session_state.review_methods
    chosen=st.multiselect("Methods",options,default=initial,format_func=label,key="review_methods",on_change=remember)
    st.caption(f"Plain ProbCover and all of its weighted versions use radius {RADIUS[bank]:.2f}. MaxHerding is gray. Only measured budgets appear.")
    if not chosen:return
    for metric,title in (("mlp","Original classifiers"),("one_nn","Cosine 1NN")):
        base=d.pivot(index="budget",columns="method",values=metric).sort_index()
        valid=[m for m in chosen if base[m].notna().any()]
        if not valid or not base.maxherding.notna().any():continue
        st.subheader(title)
        values=base.sub(base.maxherding,axis=0).round(6) if delta else base
        values=values[valid]
        partial=[label(m)+f" ({values[m].count()}/14)" for m in valid if values[m].count()<14]
        if partial:st.caption("Incomplete curves · "+" · ".join(partial))
        if metric=="one_nn" and len(valid)!=len(chosen):st.caption("Only methods with measured 1NN scores appear here.")
        if controls=="Scoreboard":
            st.dataframe(values.rename(columns=label).rename_axis("Labels").round(2),width="stretch",height="content")
            continue
        fig=go.Figure()
        for m in valid:
            points=values[m].dropna()
            unit=" pp" if delta else "%"
            fig.add_scatter(x=points.index,y=points,name=label(m),mode="lines+markers",
                            line=dict(color=COLORS.get(m),width=2 if m in REFS else 3),marker=dict(size=6),
                            hovertemplate="%{y:.2f}"+unit+"<extra>"+label(m)+"</extra>")
        fig.update_layout(height=495,hovermode="x unified",xaxis_title="Labeled images",
             xaxis=dict(tick0=200,dtick=200,range=[65,1435]),
             yaxis_title="Gain over MaxHerding (pp)" if delta else "Test accuracy (%)",
             yaxis=dict(zeroline=delta,zerolinecolor="#999DA5",rangemode="tozero" if delta else "normal"),
             legend=dict(orientation="h",y=-.20,entrywidth=260),margin=dict(l=12,r=14,t=15,b=20))
        st.plotly_chart(fig,width="stretch",key="review_plot_"+metric)


def pseudocode():
    st.markdown(r"""
### The same weight in two selectors
**Goal.** Choose images that could correct the current classifier and also help nearby images. The only labels are the ones collected for the selected images. No rechecks.

1. Normalize the training features $z_i$. Candidate $i$ is an image we could label. Target $j$ is any training image that could benefit. Both selectors choose the candidate with the largest total improvement.
$$i^*=\arg\max_{i\ {\rm available}}\sum_j\omega_j [K_{ij}-C_j]_+,\qquad [x]_+=\max(0,x).$$
   MaxHerding uses $K_{ij}=\exp(-\|z_i-z_j\|^2)$ with $h=1$. ProbCover uses $K_{ij}=\mathbf1[\|z_i-z_j\|<\delta]$. The tuned radii are 0.65 for both CIFAR encoders and 0.85 for ImageNet50.
2. Start with $C_j=0$ and $\omega_j=1$. After each pick update $C_j\leftarrow\max(C_j,K_{i^*j})$ and remove that candidate immediately. After 100 picks, label the batch once. Both original methods continue with weight 1.
3. **Change only the weight from batch two onward.** Train and calibrate the acquisition classifier on the labeled set. Call its class probabilities $p_j$. For each target take the 13 closest other training images by cosine similarity, $N_j$. These neighbors can lie outside the ball.
4. Estimate the covariance $D$ of the differences $z_j-\operatorname{mean}_{t\in N_j}z_t$. Floor eigenvalues at $10^{-6}$ of their mean. Set $h_j=\operatorname{unit}(D^{-1/4}(z_j-\bar z))$. For each observed class normalize the sum of its labeled $h$ vectors. Assign training images to the nearest such class center by cosine. Let $q_j(c)$ be the fraction of the 13 neighbors assigned class $c$.
5. Compute **Prototype Regret**. A random prediction from $p_j$ disagrees with a neighbor vote with probability $1-p_j^\top q_j$. Always predicting the most common vote would disagree with probability $1-\max_c q_j(c)$. The difference is
$$R_j=\max_c q_j(c)-p_j^\top q_j.$$
6. For **Shared Prototype Regret**, measure how often one center can help both $j$ and a neighbor $t$. At the batch start, let $I_j$ contain every pair $(i,s)$ with $i$ available and $C_j<s\le K_{ij}$. Its size adds the lengths of those intervals. For ProbCover every nonempty interval has length one, so this just counts centers.
$$S_j=\frac1{13}\sum_{t\in N_j}\frac{|I_j\cap I_t|}{|I_j|},\qquad \omega_j=S_jR_j.$$
   The intersection sums $[\min(K_{ij},K_{it})-\max(C_j,C_t)]_+$ over candidates. A target with no possible improvement contributes zero. Plain Prototype Regret uses $\omega_j=R_j$.
7. Freeze the new weights while selecting the next 100 using the same greedy rule and coverage updates. Label once and repeat through 1,400 labels. The evaluation MLP trains for 300 epochs on all labeled images. Prototypes are used only for selection.

**Small example.** Suppose 10 of 13 neighbors vote cat and 3 vote dog. If the classifier predicts cat with probability 0.3 and dog with 0.7, regret is $(10-3\cdot0.7-10\cdot0.3)/13\approx0.377$. If $S_j=0.75$, the weight is 0.283. An image newly covering two such targets scores 0.566. A second image covering three easy targets of weight 0.10 scores 0.30. Plain ProbCover takes the second image. Shared Prototype Regret takes the first.

**Why it might work.** A high score requires two things. The classifier disagrees with a consistent local prediction and the same new label can improve coverage nearby. If every neighbor votes cat, regret is $1-p_j(\text{cat})$. If no improvement helps a neighbor, $S_j=0$.

**What can be proved.** Freeze the nonnegative weights at the start of each batch. Adding centers can only increase $C_j$, so each remaining center's marginal gain can only fall. This is the diminishing-returns property. The standard greedy bound of $1-1/e$ applies to the weighted coverage improvement within one batch. It gives no guarantee about test accuracy or later batches.
""")
    st.markdown(r"""
### What else was tested?
Full-pool U-Herding uses the same $h=1$ Gaussian with weight $1-p_1+p_2$ from the classifier. Released U-Herding samples up to 35,000 candidates and changes the bandwidth from the second batch. Each released variant keeps those same rules and changes the uncertainty calculation.

* **Adjusted margin.** Let $r$ be the average probability below the two leaders. Set $u=2(p_2-r)/(p_1+p_2-2r)$, taking 1 at a tie. Shared adjusted margin uses $S_j u$. Shared adjusted Gini uses $S_j u(2-u)$.
* **Leader versus rest.** Subtract $r$ from all probabilities, clip negative values and normalize to $v$, using a uniform vector for a flat row. Let $a=\max v$. Weight $2a(1-a)$ is the chance exactly one of two draws picks the top class.
* **Separate classifier draws.** Train a second acquisition classifier with a disjoint calibration subset. If $a,b$ are the adjusted probabilities for the common leading class, use $a(1-b)+b(1-a)$. The two controls use the ordinary margin of the averaged raw probabilities and the leader score on the averaged adjusted probabilities. Evaluation still uses one MLP.
* **Brier regret.** Replace $R_j$ by half the squared difference between class probabilities and local vote shares, $B_j=\frac12\sum_c(p_j(c)-q_j(c))^2$. The distinct-neighbor version uses $[B_j-(1-\sum_c q_j(c)^2)/24]_+$. The correction reduces disagreement due to having only 13 votes. Both of these variants use the resulting weight directly, without the sharing factor.

For the other weights, see **4 methods 13.12 → Transfer → How the same weight changes selection**. The original [ProbCover](https://arxiv.org/abs/2205.11320), [MaxHerding](https://arxiv.org/abs/2407.12212) and [U-Herding](https://arxiv.org/abs/2412.20644) papers describe the reference objectives.
""")


def page():
    st.title("Acquisition results · 13.12")
    view=st.segmented_control("View",VIEWS,default="Summary",key="review_view")
    if view=="Pseudocode":
        pseudocode()
        return
    raw=pd.read_csv(DATA)
    left,right=st.columns(2)
    modes=["pooled","three","fresh","pilot","one","two"] if raw.seed.eq(3).any() else list(SEEDS)[:4]
    mode=left.selectbox("Run",modes,format_func=SEEDS.get,key="review_mode")
    conditions=set(raw.loc[raw.seed.eq(0 if mode=="pilot" else 1),"condition"])
    case=right.selectbox("Labels",[k for k in CASES if k in conditions],format_func=condition_name,key="review_labels")
    if mode=="pilot":
        st.caption("Seed 0. Each synthetic rate has its own fixed draw. CIFAR-100N uses the official human labels and clean test labels.")
    elif mode in ("pooled","three"):
        st.caption("The confirmation fixed Shared Prototype Regret on both parents before training seed 3. The three-seed mean excludes the pilot. Synthetic noise is in Pilot.")
        if raw.loc[raw.seed.eq(3),"method"].eq("regret_max").any():
            st.caption("MaxHerding + Prototype Regret was added after seeing the seed 3 controls. It is exploratory. For the two-selector ablation choose Mean of seeds 1–2.")
    elif mode=="fresh":
        st.caption("New selections and new acquisition and evaluation fits. The mean requires both seeds at the same budget. Synthetic noise and the wider reference panel are in Pilot.")
    else:
        st.caption("Single acquisition and evaluation seed. For both repeats together, choose Mean of seeds 1–2.")
    st.caption("Test-set tuning · Plain ProbCover chose one radius per feature bank on the pilot clean MLP. Both arms keep that radius throughout. Repeated seeds reuse the test images.")
    data=slice_scores(raw,mode,case)
    if view=="Summary":overview(data,mode)
    else:charts(data,mode,view=="Accuracy vs. MaxHerding")
    st.download_button("Download paired results",DATA.read_bytes(),file_name=DATA.name,mime="text/csv")
