"""Inspect one acquisition weight across matched parents and feature banks."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.dec12_comparison import CASES,condition_name

FAMILIES={
    "cross":("Shared Prototype Regret",r"S_j R_j"),
    "conditional":("Conditional regret",r"R_j+(1-m_j)g_j"),
    "pairvote":("Pair disagreement",r"\tfrac12[1-d_j(q_j(A)-q_j(B))]"),
    "total":("Total disagreement",r"1-p_j^\top q_j"),
    "allgini":("Multiclass excess Gini",r"1-\sum_c v_j(c)^2"),
    "rest":("Leader versus rest",r"2v_j(A)(1-v_j(A))"),
    "rawrest":("Leader versus rest without adjustment",r"2p_j(A)(1-p_j(A))"),
    "duel":("Leader versus runner-up",r"2v_j(A)v_j(B)"),
    "meanmargin":("Pooled margin",r"1-\bar p_j(A)+\bar p_j(B)"),
    "meanrest":("Pooled leader probability",r"2m_j(1-m_j)"),
    "crossfit":("Separate classifier draws",r"a_j(1-b_j)+b_j(1-a_j)"),
    "brier":("Brier regret",r"\tfrac12\sum_c [p_j(c)-q_j(c)]^2"),
    "distinct":("Distinct-neighbor Brier regret",r"[\tfrac12\|p_j-q_j\|^2-\tfrac{1-\|q_j\|^2}{2(k-1)}]_+"),
    "standard":("Ordinary Gini",r"1-\sum_c p_j(c)^2"),
    "adjusted":("Adjusted margin",r"u_j"),
    "miss":("Adjusted margin × miss probability",r"u_j M_j"),
    "hit":("Adjusted margin × hit probability",r"u_j (1-M_j)"),
    "rule":("Choose by training coverage",r"S_jR_j\ \text{or}\ u_j"),
    "regret":("Prototype Regret",r"R_j"),
    "joint":("Shared adjusted margin",r"S_j u_j"),
    "rawjoint":("Shared margin",r"S_j (1-p_1+p_2)"),
    "either":("Adjusted Gini",r"g_j=u_j(2-u_j)"),
    "evidence":("Top-two evidence",r"4a_j b_j/(a_j+b_j)"),
    "affinity":("Top-two affinity",r"2\sqrt{a_j b_j}/(a_j+b_j)"),
    "sharedgini":("Shared adjusted Gini",r"S_j g_j"),
    "own":("Shared regret including self",r"(1+13 S_j)R_j/14"),
    "direct":("Direct uncertainty + shared regret",r"(u_j+13 S_j R_j)/14"),
    "blend":("Uncertainty when coverage is unshared",r"S_j R_j+(1-S_j)g_j/2"),
}
METHODS={"probcover":"ProbCover","maxherding":"MaxHerding","released_uherding":"U-Herding · released",
         "uherding":"U-Herding · full pool"}
BANK={"byol":"CIFAR-100 · BYOL","simclr":"CIFAR-100 · SimCLR","imagenet50":"ImageNet50 · BYOL",
      "barlow":"CIFAR-100 · Barlow Twins","moco":"CIFAR-100 · MoCo v2+"}
COLOR={"byol":"#10AE88","simclr":"#E68319","imagenet50":"#7088F4","barlow":"#D44989","moco":"#17BBD0"}
REF={"parent_accuracy":"Matched parent","best_three":"Best of 3","best_four":"Best of 3 + released U","best_eight":"Best of 8",
     "gini":"Adjusted Gini · same parent","full_u":"Full-pool U-Herding","released_uherding":"Released U-Herding",
     "adjusted":"Adjusted margin · same parent","leader":"Leader versus rest · same parent",
     "meanmargin":"Pooled margin · same parent","meanrest":"Pooled leader · same parent",
     "brier":"Brier regret · same parent","regret":"Prototype Regret · same parent"}
STUDY={"Original":"Main comparison","Purity":"ProbCover · purity radius","Test-tuned":"ProbCover · test-tuned radius",
       "Tuned":"Tuned ProbCover · original seed","Fresh mean":"Tuned ProbCover · mean of seeds 1–2",
       "Fresh 1":"Tuned ProbCover · seed 1","Fresh 2":"Tuned ProbCover · seed 2",
       "Pilot":"Pilot · original seed","All seeds":"Mean of seeds 0–2","Additional":"Mean of seeds 1–2",
       **{f"Rule {n}":f"Matched run · seed {n}" for n in range(3)},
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
    f=a.selectbox("Target weight or rule",[k for k in FAMILIES if k in set(d.family)],
                  format_func=lambda k:FAMILIES[k][0],key="transfer_family")
    x=d[d.family.eq(f)]
    mode=b.selectbox("Experiment",[k for k in STUDY if k in set(x.study)],
                     format_func=STUDY.get,key="transfer_study")
    x=x[x.study.eq(mode)]
    case=c.selectbox("Label condition",[k for k in CASES if k in set(x.condition)],format_func=condition_name,key="transfer_case")
    x=x[x.condition.eq(case)]
    ref_names=dict(REF)
    tuned=mode=="Tuned" or mode.startswith("Fresh")
    if mode=="Test-tuned" or tuned:
        ref_names["best_eight"]="Best of 8 + test-tuned ProbCover"
    ref=st.radio("Compare against",[k for k in REF if x[k].notna().any()],format_func=ref_names.get,
                 horizontal=True,key="transfer_ref")
    if f=="rule":
        st.info("Choose once before labeling. If at least half the training images have another image within radius 0.65, use ProbCover with shared regret. Otherwise use full-pool U-Herding with the adjusted margin. This compares a family of two methods.")
        if mode=="Pilot":
            st.caption("The original results helped choose this rule. Check the additional seeds separately. The wider reference panel is available on BYOL, SimCLR and ImageNet50.")
        else:
            st.caption("Matched 300-epoch MLP runs. Seeds 1 and 2 change both acquisition and evaluation. Means require every indicated seed at that budget. The best of three is computed within each seed before averaging.")
    if tuned:
        st.caption("ProbCover uses the radius selected on the clean test MLP for each bank. Both CIFAR-100 encoders use 0.65 and ImageNet50 uses 0.85. These exploratory choices stay fixed across budgets and seeds.")
        if mode.startswith("Fresh"):
            st.caption("Both classifiers are retrained. Released U-Herding also redraws its candidate set. Only budgets with a measured released reference appear. Means require both seeds and use each seed’s strongest control before averaging.")
    elif mode=="Test-tuned":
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
    elif ref=="gini":
        st.caption("Only the uncertainty formula changes. The adjusted Gini run uses the same selector, feature bank, seed and annotation vector. Only measured pairs appear.")
    elif ref=="adjusted":
        st.caption("Only the probability factor changes. Each control uses the adjusted margin alone on the same selector. Only measured pairs appear.")
    elif ref=="leader":
        st.caption("Use the same selector and change only the weight. Positive means the alternative beat the adjusted leader-versus-rest weight.")
    elif ref in ("meanrest","meanmargin"):
        st.caption("Both arms train two acquisition classifiers with disjoint calibration sets. Only the target weight changes. The evaluation always uses one original MLP.")
    elif ref in ("brier","regret"):
        st.caption("Same neighbors, prototypes and selector. Comparing against Brier regret isolates the small-sample correction. Comparing against Prototype Regret tests the change in scoring rule.")
    elif ref=="full_u":
        st.caption("Full-pool U-Herding keeps the MaxHerding kernel and weights each target by the classifier margin uncertainty.")
    elif ref=="released_uherding":
        st.caption("Compare to the authors’ sampled U-Herding with adaptive bandwidth. Only a row with this same parent isolates the weight change.")
    else:
        caption="The reference is the highest accuracy at each budget among MaxHerding, full-pool U-Herding and ProbCover."
        if ref!="best_eight" and mode in ("Test-tuned","Purity"):
            caption+=" ProbCover uses the radius shown in each row."
        if ref=="best_four":
            caption+=" The released adaptive U-Herding implementation also competes."
        if ref=="best_eight":
            caption+=" This includes ProbCover at 0.65, plus released U-Herding, purity-calibrated ProbCover, TypiClust, NPC and weighted NPC."
            if mode=="Test-tuned" or tuned:
                caption+=" The test-tuned ProbCover control also competes."
        st.caption(caption)
    if x[ref].isna().any():
        st.caption("Only setups with a complete reference panel at the measured budget are shown.")
    x=x.dropna(subset=[ref]).copy()
    x["gain"]=(x.accuracy-x[ref]).round(6)
    st.dataframe(scoreboard(x),width="stretch",height="content",hide_index=True,
                 column_config={"Mean gain (pp)":st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Only measured pairs count. Each parent and variant share the first 100 images. A full curve has 14 budgets."+
               (" The main comparison uses one acquisition seed and the original 300-epoch MLP." if mode=="Original" else ""))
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
        weight=FAMILIES[f][0] if f!="rule" else ("Shared Prototype Regret" if parent=="probcover" else "adjusted margin")
        st.markdown(f"**{label} with {weight}**")
        st.plotly_chart(fig,width="stretch",key="transfer_"+parent)
    with st.expander("How the rule chooses a selector" if f=="rule" else "How the same weight changes selection"):
        st.markdown(r"At each pick, add up the weighted coverage improvements. Write $C_j$ for the highest similarity already achieved for target $j$.")
        st.latex(r"i^*=\arg\max_i\sum_j\omega_j\,[K_{ij}-C_j]_+,\qquad \omega_j="+FAMILIES[f][1])
        if f in ("brier","distinct"):
            st.markdown(r"""
1. Keep the parent's first 100 images, original similarity and coverage updates. Fit the same acquisition classifier and write its class probabilities as $p$.
2. Use the labeled set to fit the local prototypes in Pseudocode. Assign each of the $k=13$ other nearest training images a prototype class. Their vote fractions form $q$.
3. **Change only the weight.** Brier regret is half the squared distance between $p$ and $q$. For distinct-neighbor Brier regret subtract $(1-\|q\|^2)/(2(k-1))$ and clip at zero. This removes self-pairs from the estimate before clipping. Neighbor votes may be correlated.
4. With $p=(0.3,0.7)$ and 10 cat votes out of 13, the score drops from about 0.220 to 0.205. Freeze the weights for 100 picks, update coverage after every pick and label once. Evaluate the original MLP on every 100-image prefix through 1,400.
""")
            return
        if f in ("crossfit","meanmargin","meanrest"):
            st.markdown(r"""
1. Keep the first 100 images from the parent. Use its original similarity, candidate pool, bandwidth rule and greedy updates.
2. Fit the usual MLP on 80% of the labeled set and calibrate on the remaining 20%. **Fit a second MLP** with a different fifth held out. This costs more training time. Both models see the same set of annotations. Let their predictions be $p,q$.
3. **Change the weight.** For pooled margin use the top-two margin uncertainty of $\bar p=(p+q)/2$. For the two other rules adjust each prediction by subtracting the mean probability outside its top two, clipping at zero and normalizing. Use uniform probabilities for a flat row.
4. Choose the leading class after averaging the adjusted predictions. Let $a,b$ be the individual adjusted probabilities for that class and $m=(a+b)/2$. Pooled leader uses $2m(1-m)$. Separate draws uses $2m(1-m)+(a-b)^2/2$, the probability that one draw from each fit disagrees about the leader. Average over tied leaders. At $a=0.9,b=0.1$ the two weights are $0.50$ and $0.82$.
5. Freeze the weights for 100 picks. Update coverage after each pick. Label once, repeat to 1,400, and evaluate with the original single 300-epoch MLP.
""")
            return
        if f in ("conditional","pairvote","total","allgini","rest","rawrest","duel","standard","hit","miss","adjusted") or (tuned and f=="regret"):
            st.markdown(r"""
1. Start with the parent's first 100 images. ProbCover uses binary balls, MaxHerding uses a full Gaussian with bandwidth 1, and released U-Herding samples candidates and adjusts the bandwidth. The first two use weight 1. Released U-Herding uses $1-p_A+p_B$.
2. Train and calibrate the same acquisition classifier on the labeled set. For each training target, let $p$ be its class probabilities, $A,B$ the top two classes and $r$ the average probability of the remaining classes.
""")
            if f in ("hit","miss","adjusted"):
                st.markdown(r"""
3. Subtract the background probability $r$ from the two leaders. Compute $u_j=2(p_B-r)/(p_A+p_B-2r)$. Use 1 for a tie. A certain winner gets 0. If the whole vector is zero, use ones.
4. **Change the target weight.** The adjusted margin alone uses $u_j$. For the two variants, count how many of the $N$ available center images could improve coverage for $j$. Call that number $k_j$. A hypothetical random batch of $b=100$ distinct images misses all of them with probability $M_j=\binom{N-k_j}{b}/\binom{N}{b}$. The miss variant favors targets with few alternatives. The hit variant favors those with many. The actual selection stays greedy.

   Suppose 2 out of 5 centers could help. Three of the 10 possible pairs miss them both. If $u_j=0.8$, the two weights for a batch of 2 would be $0.8(0.3)=0.24$ and $0.8(0.7)=0.56$.
""")
            elif f in ("allgini","rest","standard","rawrest","duel"):
                st.markdown(r"""
3. For adjusted weights subtract $r$ from each class, clip negative values to zero and normalize. Set $v_c=[p_c-r]_+/\sum_k[p_k-r]_+$, using a uniform vector when the sum vanishes.
4. **Change the target weight.** Imagine two independent class draws. Ordinary Gini counts any disagreement under $p$. Multiclass excess Gini counts any disagreement under $v$. Leader versus rest asks whether exactly one draw is the top class $A$. Its unadjusted version uses $p$. Leader versus runner-up counts only pairs containing $A$ and $B$.

   For $p=(0.50,0.25,0.25,0)$, the adjusted distribution is $v=(0.6,0.2,0.2,0)$. Leader versus rest gets $2(0.6)(0.4)=0.48$. Without the adjustment it gets $2(0.5)(0.5)=0.50$. Counting only the strongest rival gives $2(0.6)(0.2)=0.24$.
""")
            else:
                st.markdown(r"""
3. Use only the observed labels to fit the class prototypes described under Pseudocode. Find the 13 nearest other eligible training images by raw cosine similarity. Predict their classes with the prototypes. Let $q_c$ be the fraction voting for class $c$, $m=\max_c q_c$ and $R=m-p^\top q$. Compute $d=(p_A-p_B)/(p_A+p_B-2r)$ and $g=1-d^2$. Set $d=0$ when the leaders tie.
4. **Change the target weight.** Prototype regret counts excess disagreement $R$. Total disagreement adds the unavoidable vote split $1-m$. Conditional regret counts that split in proportion to $g$. Pair disagreement uses the probability that a model draw and a vote disagree on $A$ versus $B$, splitting outside votes equally. Average over tied runners-up.

   For $p=(0.70,0.20,0.10)$ and 13 votes for the second class, $R=0.80$, $m=1$ and $d=5/7$. Conditional regret gives $0.80$ and Pair disagreement gives $6/7$.
""")
            st.markdown(r"""
5. Freeze the weights for 100 picks. After each pick set $C_j=\max(C_j,K_{i^*j})$ and remove the selected image. Label the batch once and keep every annotation. Evaluate the unchanged 300-epoch MLP. Repeat through 1,400 labels.
""")
            return
        if f=="rule":
            st.markdown(r"""
1. On unit training features, let $d_j$ count **other** images within 0.65 of $j$. Compute $D=\frac{1}{n}\sum_j \mathbf{1}[d_j>0]$ once. The selected method stays fixed for every budget.
2. If $D\geq 0.5$, use ProbCover's binary balls. Change the unit weight to $S_jR_j$ as defined below. On CIFAR-100, 66.0% of BYOL images and 55.0% of SimCLR images have a neighbor.
3. If $D<0.5$, use the full-pool U-Herding Gaussian, $h=1$. Change its original classifier weight $1-p_1+p_2$ to $u_j$ below. Skip neighbors and prototypes entirely in this branch. Only 33.7% of ImageNet50 images have a neighbor.
4. Select the first 100 as the chosen parent would. Label these once and keep every label. Before each later batch, train the original acquisition MLP and calibrate its probabilities $p$ on the labeled set. Let $p_1,p_2$ be its top two class probabilities and $r$ the mean of the rest.

**Sparse branch** uses $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ on unit training features. Subtract the common background and normalize the top pair.

$$\omega_j=u_j=\frac{2(p_2-r)}{p_1+p_2-2r}.$$

Use 1 for a uniform prediction. For $(.60,.30,.05,.05)$ the original U-Herding uncertainty is $.70$. The adjusted margin is $.625$.

**Dense branch** uses $K_{ij}=\mathbf{1}[\lVert z_i-z_j\rVert<0.65]$. At the start of the batch $C_j$ is 1 if an already labeled image covers $j$. Let $N_j$ be the 13 nearest other training images. Classify the training pool by class prototypes fitted only on the labeled images, as in the Shared Prototype Regret pseudocode. Let $q_j$ be the class fractions of those 13 predictions. Count how often the same available center $i$ can newly cover both $j$ and a neighbor.

$$S_j=\frac{\sum_{t\in N_j}\sum_i K_{ij}K_{it}(1-C_j)(1-C_t)}{13\sum_i K_{ij}(1-C_j)},\quad
\omega_j=S_j\left(\max_c q_j(c)-\sum_c p_j(c)q_j(c)\right).$$

Use $S_j=0$ for an empty denominator. If the entire sharing vector is zero, use all ones. If 13 out of 26 possible center and neighbor pairs share coverage, $S_j=0.5$. With unanimous cat votes and a classifier probability of $0.2$ for cat, the weight is $0.5(1-0.2)=0.4$.

**Both branches** keep the weights fixed for 100 selections. Begin with the best coverage $C_j$ from labeled centers. After each selection remove the chosen candidate and update $C_j\leftarrow\max(C_j,K_{i^*j})$. Label the 100 images together. Evaluate with the same 300-epoch MLP as the parent and repeat through 1,400 labels.
""")
            return
        if f in ("evidence","affinity","either"):
            st.markdown(r"""
1. Select the parent's original first 100 images and label them once. Keep all labels. ProbCover uses a binary radius test. MaxHerding uses $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ on unit features. Both give every target weight 1. Released U-Herding keeps its candidate subsample and adaptive bandwidth. Its original weight is $1-p_1+p_2$.
2. Train the acquisition MLP on the labeled set and calibrate its probabilities as in U-Herding. For each target, let $p_1,p_2$ be its two largest probabilities. Subtract the mean $r$ of the remaining probabilities to measure how far the two leading classes stand above the rest.

$$a=p_1-r,\qquad b=p_2-r,\qquad M=a+b,\qquad g=\frac{4ab}{M^2}.$$

3. **Change only the target weight.** Adjusted Gini uses $g$. Evidence uses $Mg$ to favor close decisions between two plausible classes. Affinity uses $\sqrt{g}$ to give relatively more weight to less even races. With a uniform prediction, Gini and affinity are 1 and evidence is 0.

    For $(.45,.45,.05,.05)$ and $(.27,.27,.23,.23)$ the top two tie. Gini and affinity give both images 1. Evidence gives the first image $0.80$ and the second $0.08$. When $a=0.3$ and $b=0.1$, Gini is $0.75$, affinity is $0.87$ and evidence is $0.30$.

4. Start with $C_j=\max_{\ell\in L}K_{\ell j}$ for the labeled set $L$. Freeze the weights for 100 picks. After each pick update $C_j\leftarrow\max(C_j,K_{i^*j})$ and remove that image from the candidates. Get the whole batch labeled once, train the same evaluation MLP as the parent and repeat to 1,400 labels.
""")
            return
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
