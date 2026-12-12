"""Paired budget curves for the current acquisition experiments."""
from pathlib import Path

import pandas as pd
import streamlit as st


STUDIES = {
    "Provisional neighborhood agreement": ("provisional_agreement_20261212", ("paired.csv", "confirmation/paired.csv")),
    "Neighborhood agreement inside Netta’s NPC": ("npc_region_agreement_20261212", ("paired.csv",)),
    "Class alignment of uncovered directions": ("directional_label_weight_20261212", ("paired.csv", "fresh_simclr/paired.csv")),
    "Unrepresented clusters": ("hierarchy_coverage_20261212", ("simclr/paired.csv", "imagenet50/paired.csv", "local_cifar/paired.csv")),
    "Classifier and graph margin": ("peer_margin_20261212", ("original/paired.csv", "fresh_simclr/paired.csv")),
    "Learned Gaussian and ball mixture": ("learned_ball_gaussian_20261212", ("paired.csv",)),
    "Angular neighborhood error": ("semantic_task_error_20261212", ("cifar/paired.csv", "stl/paired.csv")),
}
NAMES = {
    "learned_blend":"Learned mixture", "half_blend":"Fixed 50/50 mixture",
    "agreement_pc":"ProbCover with neighborhood agreement", "agreement_max":"MaxHerding with neighborhood agreement",
    "agreement_npc":"NPC with neighborhood agreement", "paired_npc":"Matched original NPC",
    "directional_pc":"ProbCover with class-aligned directions", "directional_max":"MaxHerding with class-aligned directions",
    "shuffled_pc":"ProbCover with permuted labels", "shuffled_max":"MaxHerding with permuted labels",
    "graph_probcover":"ProbCover with graph angle", "raw_probcover":"ProbCover with raw angle",
    "graph_maxherding":"MaxHerding with graph angle", "raw_maxherding":"MaxHerding with raw angle",
    "single_probcover":"ProbCover · one cluster scale", "multi_probcover":"ProbCover · multiple cluster scales",
    "single_maxherding":"MaxHerding · one cluster scale", "multi_maxherding":"MaxHerding · multiple cluster scales",
    "peer_signed":"Graph-signed U-Herding margin", "peer_rescue":"U-Herding with unit weight on disagreement",
    "paired_u":"U-Herding on its own replayed history", "best_six":"Best of six published acquisition controls",
    "best_three":"Best of MaxHerding, U-Herding and ProbCover", "best_eight":"Best of eight paper controls",
    "maxherding":"MaxHerding", "uherding":"U-Herding with classifier margin", "probcover":"ProbCover",
    "npc_original":"Original NPC", "weighted_npc_original":"Weighted NPC",
    "released_uherding":"Released U-Herding", "pc_calibrated":"Calibrated ProbCover", "typiclust":"TypiClust",
    "byol":"CIFAR-100 · BYOL", "simclr":"CIFAR-100 · SimCLR", "imagenet50":"ImageNet50 · BYOL",
    "fresh_simclr":"CIFAR-100 · SimCLR · independent draw", "stl":"STL-10 · SimCLR",
}


def files(root, study):
    folder, names = STUDIES[study]
    return [root/folder/f for f in names if (root/folder/f).is_file()]


def pseudocode(study):
    if study == "Neighborhood agreement inside Netta’s NPC":
        st.markdown(r"""
1. Start Netta’s NPC with no labeled images. Make a graph on unit training features. Two images are connected when their Euclidean distance is below $0.65$. Retain the release’s acquisition schedule, both AUM passes, tie handling and 500-epoch classifier.
2. In the **reference**, each target that belongs to a candidate’s ball and is still uncovered contributes one vote. Pick the candidate with the most votes and remove the targets it covers. NPC uses its AUM filter to decide which labeled examples count as centers for the next selection.
3. **Change the vote.** Before each group of choices, let original NPC propose that group on a temporary copy of the current graph. The proposal uses features alone. For each eligible target $j$, find its nearest center $a_j$ among the retained centers and this proposal. Count how many of its 13 nearest other training images have that same center. Use $\omega_j=(1+\mathrm{count})/14$. Eight agreeing neighbors give $9/14$ of a vote.
4. **Select with those votes** on the saved starting graph. A candidate now scores $\sum_{j\text{ newly covered}}\omega_j$. Label the real choices once. Run the original AUM filter and classifier. At each budget the lower chart evaluates raw 1NN on the very same AUM-retained labels.
""")
    elif study == "Class alignment of uncovered directions":
        st.markdown(r"""
1. Run the ordinary parent for the first 100 labels. For every eligible image $j$, find its nearest labeled image $a$. The difference $d_j=z_j-z_a$ is the feature direction in which its current representative misses it.
2. For every labeled image $i$, calculate $r_i=(z_i-\bar z_L)^\top d_j$. This measures where $i$ sits along that direction relative to the average labeled feature. Add the $r_i$ separately for each observed class $c$.
3. **Change one weight.** With $C$ possible classes, set $\omega_j=\frac{\sum_c(\sum_{i:y_i=c}r_i)^2}{(1-1/C)\sum_i r_i^2}$. Use one if the denominator vanishes. For $C=2$ and $r=(1,1,-1,-1)$, labels $(A,A,B,B)$ give four votes, while $(A,B,A,B)$ give zero. Both original parents give one vote. The permutation control shuffles the labels available in that round before computing the same weight.
4. **MaxHerding** picks the candidate $i$ maximizing $\sum_j\omega_j[K_{ij}-\max_{s\in S}K_{sj}]_+$. **ProbCover** maximizes $\sum_{j\text{ newly covered by }i}\omega_j$ in its original radius graph. Update covered targets after each choice, get the 100 labels together, then recompute the weights. Both methods use the original evaluation classifier.
""")
    elif study == "Unrepresented clusters":
        st.markdown(r"""
1. Group the eligible training features without labels. Repeatedly split the largest group into two by spherical two-means, stopping at 1,400 groups. A *cut at $k$* means taking the $k$ groups present after $k-1$ splits.
2. For a batch ending at $B$ labeled images, let $C$ be the dataset's number of classes. At a given cut, $I_k(j)=1$ if no selected image belongs to target $j$'s group. The single-scale version uses $k=\lfloor\sqrt{C(B+1)}\rfloor$ and gives $j$ weight $1+I_k(j)$. An unrepresented group votes twice and a represented group votes once.
3. The multiscale version averages that same indicator across cuts: draw $s$ uniformly between $\log C$ and $\log(B+1)$, and use $\omega_j=1+\mathbb E[I_{\lfloor e^s\rfloor}(j)]$. The code computes this average exactly from the tree. At either scale, update group occupancy after every selection in the batch.
4. ProbCover sums these weights over newly covered radius neighbors. MaxHerding sums the weights times the ordinary positive Gaussian coverage improvement. Both original parents give every target weight one. Only the selected images receive labels. Both arms train the same original classifier.
""")
    elif study == "Classifier and graph margin":
        st.markdown(r"""
1. Select the first 100 images by full-pool MaxHerding. Each subsequent round trains and calibrates the original U-Herding classifier on the labels available in that arm. For target $j$, denote the two highest probabilities by $p_1,p_2$ and their difference by $m_j=p_1-p_2$. Ordinary U-Herding sets $\omega_j=1-m_j$.
2. Build the published 50-neighbor cosine graph from eligible training features. For each class, give its labeled images equal total source mass. Diffuse those votes on the graph and take the highest-scoring class as the graph's prediction.
3. If classifier and graph agree, both variants keep $1-m_j$. If they disagree, the signed version uses $1+m_j$ and the unit-weight version uses $1$. For $p_1=.8,p_2=.1$ and a disagreement, the three target weights are $.3$, $1.7$ and $1$.
4. The original selector sums $\omega_j[K_{ij}-c_j]_+$, picks the best candidate and updates coverage $c_j$. Repeat to finish 100 picks, obtain their ordinary labels and refit. The graph chooses no replacements for existing annotations. The paired U replay uses the same runner on its own history.
""")
    elif study == "Learned Gaussian and ball mixture":
        st.markdown(r"""
1. Take the original 100 MaxHerding labels. For every pair of labeled images compute Gaussian similarity $K=\exp(-\|z_i-z_j\|^2)$ and $O=1$ if their distance is below 0.65.
2. Fit $a+bK+cO$ to the observed event that both images have the same label. Minimize squared error with $b,c\ge 0$. A flat fit falls back to MaxHerding. The matched 50/50 control uses equal coefficients.
3. With these coefficients fixed for the batch, choose the image that maximizes $bG_i+cP_i$. $G_i=\sum_j[K_{ij}-\max_{s\in S}K_{sj}]_+$ is the original MaxHerding gain. $P_i$ counts the newly covered targets in ProbCover's radius ball. $S$ includes images already selected in this batch.
4. Update both coverages after every pick, get 100 new labels, then refit the coefficients. Train the original MLP on all labeled examples at each measured budget. The Gaussian-only and ball-only endpoints are the original two acquisition scores.
""")
    elif study == "Provisional neighborhood agreement":
        st.markdown(r"""
1. From the current labeled set, let the ordinary parent propose 100 images. The proposal uses their features alone.
2. Assign every eligible target $j$ to its nearest center $a_j$ among the already labeled and proposed images. Among $j$ and its 13 nearest other training images, count how many have the same center as $j$. Divide by 14 to get $\omega_j$. Ten agreeing neighbors give $11/14$.
3. Return to the start of the same batch. MaxHerding sums $\omega_j[K_{ij}-\max_{s\in S}K_{sj}]_+$, or ProbCover sums $\omega_j$ over newly covered targets. The ordinary parent uses $\omega_j=1$. Update the appropriate coverage after each pick.
4. Label exactly the 100 images from this second pass. Repeat to 1,400 and evaluate the same classifier on all observed labels.
""")
    else:
        st.markdown(r"""
1. Take the ordinary parent's first 100 images. Build a 50-neighbor graph from eligible training features. Its leading graph eigenvectors give every image a coordinate $v_j$. The raw-angle control uses the original features as $v_j$.
2. For each target $j$, find its nearest currently labeled image $a$ in the original feature space. Compute $e_j=\arccos(\langle v_j,v_a\rangle/(\|v_j\|\|v_a\|))/\pi$. This is the probability a random hyperplane through the origin puts the two on opposite sides.
3. Use $\omega_j=0.5+e_j$ for the next batch. A 90-degree separation gives weight one. The original MaxHerding and ProbCover each use one for every target. Both the raw and graph variants preserve the parent's original distances, coverage and classifier.
4. Update coverage after each pick. Get the next 100 ordinary labels, recompute the weights and repeat. Each arm trains on its own labeled images.
""")


def render(root: Path, condition_name):
    studies = [s for s in STUDIES if files(root,s)]
    study = st.selectbox("Acquisition study", studies, key="cov_recent_study")
    view = st.segmented_control("Acquisition study view", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy vs. reference", key="cov_recent_view")
    if view == "Pseudocode":
        pseudocode(study)
        return
    parts = []
    for path in files(root,study):
        part = pd.read_csv(path).rename(columns={"method":"candidate", "arm":"candidate", "accuracy":"candidate_accuracy", "ref_accuracy":"reference_accuracy"})
        if "bank" not in part:
            part["bank"] = path.parent.name if path.parent.name in {"stl","simclr","imagenet50"} else "fresh_simclr"
        if "draw" not in part:
            part["draw"] = 0
        mapping={"strongest_three":"best_three", "strongest_paper":"best_six", "signed_peer":"peer_signed", "rescue_peer":"peer_rescue"}
        for field in ["candidate","reference","winning_reference"]:
            part[field] = part[field].replace(mapping)
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    names = lambda key: NAMES.get(key,key)
    l, r = st.columns(2)
    banks = [b for b in ("byol","simclr","imagenet50","fresh_simclr","stl") if b in set(rows.bank)]
    bank = l.selectbox("Feature bank",banks,format_func=names,key="cov_recent_bank")
    rows = rows[rows.bank.eq(bank)]
    candidates = [k for k in NAMES if k in set(rows.candidate)]
    candidate = r.selectbox("Acquisition method",candidates,format_func=names,key="cov_recent_method")
    rows = rows[rows.candidate.eq(candidate)]
    l, r = st.columns(2)
    first_ref = "paired_npc" if candidate == "agreement_npc" else "best_three"
    references = [k for k in (first_ref,"best_three","best_eight",*NAMES) if k in set(rows.reference)]
    ref = l.selectbox("Paired reference",list(dict.fromkeys(references)),format_func=names,key="cov_recent_reference")
    rows = rows[rows.reference.eq(ref)]
    conditions = ["clean",*(f"sym{i}" for i in (20,30,40,50)),*(f"asym{i}" for i in (20,30,40,50)),"cifar100n"]
    case = r.selectbox("Label condition", [c for c in conditions if c in set(rows.condition)],
                       format_func=condition_name,key="cov_recent_condition")
    rows = rows[rows.condition.eq(case)]
    if "draw" in rows and rows.draw.nunique()>1:
        draw = st.selectbox("Annotation draw",sorted(rows.draw.unique()),key="cov_recent_draw",
                            format_func=lambda n: "Original draw" if n == 0 else str(n))
        rows = rows[rows.draw.eq(draw)]
    output = st.radio("Presentation",["Scoreboard","Figures"],horizontal=True,key="cov_recent_output")
    npc = candidate == "agreement_npc"
    metrics = (("mlp", "Released NPC classifier · 500 epochs" if npc else "Original MLP"),
               ("one_nn", "1NN on AUM-retained labels" if npc else "1NN"))
    for metric, label in metrics:
        block = rows[rows.metric.eq(metric)].sort_values("budget")
        st.markdown(f"**{label}**")
        if block.empty:
            st.caption("Awaiting paired evaluations.")
            continue
        if block.budget.duplicated().any():
            raise ValueError("Multiple scores for the same displayed budget")
        st.caption(f"{int(block.delta_pp.gt(0).sum())}/{len(block)} wins · {block.delta_pp.mean():+.2f} pp mean gain")
        frame = block.set_index("budget").rename_axis("Labeled images")
        if output == "Figures":
            if view == "Accuracy":
                st.line_chart(frame[["candidate_accuracy","reference_accuracy"]].rename(
                    columns={"candidate_accuracy":"Candidate (%)","reference_accuracy":"Reference (%)"}),
                    color=["#3156b5","#71747b"], x_label="Labeled images", y_label="Test accuracy (%)")
            else:
                st.line_chart(frame.delta_pp.rename("Gain (pp)"),color="#3156b5", x_label="Labeled images",
                              y_label="Gain over reference (pp)")
        else:
            cols=["candidate_accuracy","reference_accuracy","winning_reference"]
            if view != "Accuracy":
                cols.insert(2,"delta_pp")
            table=frame[cols].copy()
            table["winning_reference"]=table.winning_reference.map(names)
            st.dataframe(table.rename(columns={"candidate_accuracy":"Candidate (%)","reference_accuracy":"Reference (%)",
                "delta_pp":"Gain (pp)","winning_reference":"Reference used"}).round(2).reset_index(),
                hide_index=True,width="stretch")
