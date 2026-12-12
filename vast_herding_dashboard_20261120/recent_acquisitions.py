"""Paired budget curves for the current acquisition experiments."""
from pathlib import Path

import pandas as pd
import streamlit as st


STUDIES = {
    "Learned Gaussian and ball mixture": ("learned_ball_gaussian_20261212", ("paired.csv",)),
    "Provisional neighborhood agreement": ("provisional_agreement_20261212", ("paired.csv", "confirmation/paired.csv")),
    "Angular neighborhood error": ("semantic_task_error_20261212", ("cifar/paired.csv", "stl/paired.csv")),
}
NAMES = {
    "learned_blend":"Learned mixture", "half_blend":"Fixed 50/50 mixture",
    "agreement_pc":"ProbCover with neighborhood agreement", "agreement_max":"MaxHerding with neighborhood agreement",
    "graph_probcover":"ProbCover with graph angle", "raw_probcover":"ProbCover with raw angle",
    "graph_maxherding":"MaxHerding with graph angle", "raw_maxherding":"MaxHerding with raw angle",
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
    if study == "Learned Gaussian and ball mixture":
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
        part = pd.read_csv(path).rename(columns={"method":"candidate"})
        if "bank" not in part:
            part["bank"] = "stl" if path.parent.name=="stl" else "fresh_simclr"
        if "draw" not in part:
            part["draw"] = 0
        part["reference"] = part.reference.replace({"strongest_three":"best_three"})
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
    references = [k for k in ("best_three","best_eight",*NAMES) if k in set(rows.reference)]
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
    for metric, label in (("mlp","Original MLP"),("one_nn","1NN")):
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
