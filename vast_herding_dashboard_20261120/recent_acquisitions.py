"""Paired budget curves for the current acquisition experiments."""
from pathlib import Path

import pandas as pd
import streamlit as st


STUDIES = {
    "Shared coverage in ProbCover": ("shared_replacements_20261212", ("original/paired.csv",)),
    "ProbCover · 95% purity radius": ("matched_radius_20261212", ("paired.csv",)),
    "ProbCover · exploratory radius": ("radius_winners_20261212", ("paired.csv",)),
    "Neighborhood signal in MaxHerding": ("neighbor_signal_20261212", ("paired.csv",)),
    "Background-adjusted classifier margin": ("chance_margin_20261212", ("paired.csv",)),
    "Prototype regret in acquisition": ("prototype_regret_20261212", ("paired.csv",)),
    "Adjusted margin across selectors": ("coverage_margin_20261212", ("paired.csv",)),
    "One weight across both kernels": ("co_coverage_20261212", ("paired.csv",)),
    "Changing only the first 100 images": ("spectral_start_20261212", ("paired.csv",)),
    "Shared thresholds in MaxHerding": ("shared_threshold_20261212", ("paired.csv",)),
    "Isolated images in ProbCover": ("selection_pilot_20261212", ("paired.csv",)),
    "Underrepresented targets": ("kernel_deficit_20261212", ("paired.csv",)),
    "Local dimension": ("inverse_dimension_20261212", ("paired.csv",)),
    "Provisional neighborhood agreement": ("provisional_agreement_20261212", ("paired.csv", "confirmation/paired.csv")),
    "Neighborhood agreement inside Netta’s NPC": ("npc_region_agreement_20261212", ("paired.csv",)),
    "Neighborhood agreement with a shared classifier": ("agreement_common_classifier_20261212", ("paired.csv",)),
    "Class alignment of uncovered directions": ("directional_label_weight_20261212", ("paired.csv", "fresh_simclr/paired.csv")),
    "Local benefit of adding labels": ("local_learning_progress_20261212", ("acquisition_pairs.csv","fresh_simclr/paired.csv")),
    "Uncertainty a label can resolve nearby": ("transfer_uncertainty_20261212", ("fresh_simclr/paired.csv",)),
    "Unrepresented clusters": ("hierarchy_coverage_20261212", ("simclr/paired.csv", "imagenet50/paired.csv", "local_cifar/paired.csv")),
    "Classifier and graph margin": ("peer_margin_20261212", ("original/paired.csv", "fresh_simclr/paired.csv")),
    "Learned Gaussian and ball mixture": ("learned_ball_gaussian_20261212", ("paired.csv",)),
    "Angular neighborhood error": ("semantic_task_error_20261212", ("cifar/paired.csv", "stl/paired.csv")),
}
NAMES = {
    "joint_max":"MaxHerding · shared coverage times adjusted margin",
    "rawjoint_pc":"ProbCover · shared coverage times ordinary margin",
    "rawjoint_max":"MaxHerding · shared coverage times ordinary margin",
    "cross_pc":"ProbCover · shared coverage times prototype regret",
    "cross_max":"MaxHerding · shared coverage times prototype regret",
    "seed_shared_pc":"Spectral first batch → shared ProbCover",
    "seed_pc":"Spectral first batch → plain ProbCover",
    "spectral_direct":"Spectral design at every budget",
    "chance_pc":"ProbCover · adjusted margin", "margin_pc":"ProbCover · ordinary margin",
    "joint_pc":"ProbCover · shared coverage times adjusted margin",
    "released_chance":"Released U-Herding · adjusted margin", "paired_margin":"Released U-Herding · paired original margin",
    "regret_pc":"ProbCover · prototype regret", "regret_max":"U-Herding · prototype regret",
    "total_pc":"ProbCover · total disagreement", "total_max":"U-Herding · total disagreement",
    "neighbor_signal":"MaxHerding · neighborhood signal", "neighbor_global":"Control · global covariance",
    "self_signal":"Control · single image", "chance_margin":"Background-adjusted margin",
    "pair_margin":"Top-two margin", "uherding_replay":"Replayed classifier U-Herding",
    "pc_tuned":"ProbCover · exploratory radius", "best_matched":"Best of four and replayed U-Herding",
    "best_with_tuned":"Best matched baseline including exploratory ProbCover",
    "shared_cal":"Shared coverage", "delegate_cal":"Votes from isolated images",
    "shared_tuned":"Shared coverage", "delegate_tuned":"Votes from isolated images",
    "unit_tuned":"Plain ProbCover at the exploratory radius",
    "best_four":"Best of MaxHerding, U-Herding and both ProbCover radii",
    "best_five":"Best of MaxHerding, U-Herding and three ProbCover radii",
    "best_nine":"Best of eight paper controls and tuned ProbCover",
    "shared_pc":"Shared-coverage ProbCover", "independent_pc":"Independent-center control",
    "threshold_max":"MaxHerding with a shared threshold", "count_max":"MaxHerding with shared centers",
    "delegate_pc":"ProbCover with votes from isolated images", "any_peer_pc":"Any uncovered neighbor can receive a vote",
    "deficit_pc":"ProbCover · favor underrepresented targets", "opposite_pc":"ProbCover · reverse the weight",
    "deficit_max":"MaxHerding · favor underrepresented targets", "opposite_max":"MaxHerding · reverse the weight",
    "ild_max":"MaxHerding with inverse local dimension", "ild_pc":"ProbCover with inverse local dimension",
    "learned_blend":"Learned mixture", "half_blend":"Fixed 50/50 mixture",
    "agreement_pc":"ProbCover with neighborhood agreement", "agreement_max":"MaxHerding with neighborhood agreement",
    "agreement_npc":"NPC with neighborhood agreement", "paired_npc":"Matched original NPC",
    "directional_pc":"ProbCover with class-aligned directions", "directional_max":"MaxHerding with class-aligned directions",
    "shuffled_pc":"ProbCover with permuted labels", "shuffled_max":"MaxHerding with permuted labels",
    "progress_pc":"ProbCover with locally measured benefit", "permuted_progress_pc":"ProbCover with spatially permuted benefits",
    "transfer_pc":"ProbCover with transferable uncertainty", "transfer_max":"MaxHerding with transferable uncertainty",
    "point_pc":"ProbCover with point uncertainty", "point_max":"MaxHerding with point uncertainty",
    "neighbor_pc":"ProbCover with average neighbor uncertainty", "neighbor_max":"MaxHerding with average neighbor uncertainty",
    "best_three_shared":"Best of three with the same classifier", "best_six_shared":"Best of six with the same classifier",
    "best_native_eight":"Best of eight with their original classifiers",
    "best_with_graph":"Best across shared, native and graph classifiers",
    "best_with_cs":"Expanded comparison including Correct & Smooth",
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
    if study == "Changing only the first 100 images":
        st.markdown(r"""
**Does a better first batch help later?** Only the first 100 images change relative to each method's own parent.

1. Build a graph connecting each training image to its 50 closest training neighbors. Use the top $C$ eigenvectors of the symmetric normalized graph, where $C$ is the number of classes. Scale their rows $\phi_i$ by $\sqrt{N/C}$, where $N$ is the training pool size.
2. Start with $A=I$. Choose the remaining image with the largest $\|A^{-1}\phi_i\|^2/(1+\phi_i^\top A^{-1}\phi_i)$. Update $A\leftarrow A+\phi_i\phi_i^\top$. This score is the reduction in the trace of $A^{-1}$, a measure of remaining uncertainty about the graph directions.
3. Repeat until 100 images are selected. Label them once. Mark all training images within the original ProbCover radius of 0.65 as covered by these selections.
4. **Plain continuation** gives every uncovered image one vote. **Shared continuation** gives target $j$ the probability that a randomly chosen center covering it also newly covers a random one of its 13 nearest other training neighbors. Recompute the weights once per batch. Select the center with most remaining votes and update coverage after each choice.
5. Label each new 100 once. Evaluate all labeled images with the original MLP and cosine 1NN. The score at 100 was already known, so read the separate results from 200 onward.
""")
    elif study == "One weight across both kernels":
        st.markdown(r"""
**One change to the target weight.** The idea is to favor an uncertain target when improving it can help its neighbors too.

1. Label each parent's usual first 100. ProbCover uses $K_{ij}=1$ inside the original radius of 0.65 and 0 outside. MaxHerding uses $K_{ij}=\exp(-\|z_i-z_j\|^2)$ on unit features. Write $c_j=\max_{i\text{ selected}}K_{ij}$.
2. At the start of each batch use the 13 nearest other training images $N_j$. For each target compute
$$S_j=\frac{\sum_{t\in N_j}\sum_i[\min(K_{ij},K_{it})-\max(c_j,c_t)]_+}{13\sum_i[K_{ij}-c_j]_+}.$$
   Use zero for an empty denominator. Here $[a]_+=\max(a,0)$. Imagine picking a center and a similarity level that would improve $j$. $S_j$ is the probability that the same choice improves a random neighbor. For example, overlapping improvement intervals $(0.4,0.8]$ and $(0.6,0.9]$ share half the first interval. In ProbCover this is the fraction of common new centers.
3. Train the original acquisition classifier on the labeled images. For each training target sort its probabilities into $p_1\ge p_2\ge \dots$ and let $r$ be the average of all except the top two.
4. **Adjusted** sets $\omega_j=S_j\,2(p_2-r)/(p_1+p_2-2r)$, using $S_j$ on a full tie. **Ordinary** sets $\omega_j=S_j(1-p_1+p_2)$. **Prototype regret** sets $\omega_j=S_j(\max_c q_c-\sum_c p_c q_c)$, where $q_c$ is the fraction of the 13 neighbors predicted as class $c$ by local prototypes. Match probabilities by class before multiplying. The prototype classifier only helps with selection.
5. Freeze these weights for 100 selections. Choose the available $i$ maximizing $\sum_j\omega_j[K_{ij}-c_j]_+$, updating each $c_j$ after every selection. Label the next 100 once. Evaluate with the original raw-feature MLP and cosine 1NN.
""")
    elif study == "Adjusted margin across selectors":
        st.markdown(r"""
**Does one uncertainty weight improve the original selectors?**

1. Select and label the parent's ordinary first 100. Fit U-Herding's acquisition MLP on this arm's own labeled images. Sort its calibrated probabilities $p_1\ge p_2\ge\dots$ for each training image.
2. Original ProbCover weights every uncovered target equally. Original U-Herding uses $1-p_1+p_2$. **Instead subtract the mean of the remaining probabilities** $r=\operatorname{mean}(p_3,\ldots,p_C)$ from the top two and renormalize their margin.

$$u=\frac{2(p_2-r)}{p_1+p_2-2r}$$

   Use 1 for a flat distribution. With $(0.6,0.3,0.05,0.05)$ we obtain $r=0.05$ and $u=0.625$. Mixing each probability halfway with a uniform prediction leaves $u$ unchanged. The ordinary uncertainty changes from 0.70 to 0.85.
3. The primary variant uses $\omega_j=u_j$. A separate ProbCover variant uses $\omega_j=u_jS_j$. For $S_j$ draw one of the 13 nearest other training images and one center that can newly cover $j$, uniformly and independently. $S_j$ is the probability that this center can also newly cover that neighbor. Use zero for a covered target.
4. Keep weights fixed for 100 selections. ProbCover sums them over newly covered images in the original 0.65 ball. Released U-Herding keeps the authors' sampled candidates and adaptive bandwidth and maximizes $\sum_j\omega_j[K_{ij}-c_j]_+$. Update coverage immediately after each selection. Label the full batch once.
5. Test on all labeled images with the original MLP and raw 1NN. Compare the joint vote with each individual factor. The released run has its own unchanged replay. Each comparison uses matched data and annotation hashes.
""")
    elif study == "Prototype regret in acquisition":
        st.markdown(r"""
**The prototype helps choose labels. All curves keep the original evaluation classifier.**

1. Start with the ordinary parent's first 100 images. ProbCover uses its historical radius 0.65 here. Full-pool U-Herding starts with unit-weight MaxHerding. Both label the first batch once.
2. Train U-Herding's calibrated acquisition MLP on this arm's current labeled images. Its probabilities for target $j$ are $p_j$. Separately use a predictor trained on the same labels. For unit raw features $z_j$, compute $C=\operatorname{Cov}(z_j-\bar z_{N_j})$ from the 13 nearest other training images $N_j$. Transform $z_j$ to the unit vector along $C^{-1/4}(z_j-\bar z)$. Average transformed labeled images of each class and normalize. Predict the class of each training image by cosine to these averages.
3. Let $q_j(c)$ be the fraction of the 13 neighbors predicted to be class $c$. These are model predictions. None of their hidden labels enter the vote.
4. **Change only the weight.** ProbCover uses one. U-Herding uses one minus the gap between its top two probabilities. The control gives $\omega_j=1-p_j^\top q_j$. The candidate subtracts the disagreement even the best single class would have with the votes.

$$\omega_j=\max_c q_j(c)-p_j^\top q_j$$

   For illustration, take $p=(0.95,0.05)$ and ten votes split $q=(0.1,0.9)$. Total disagreement is 0.86. The best single answer still disagrees with 0.10 of the votes, so the remaining regret is 0.76. A 50–50 split gives zero regret in this two-class case.
5. Choose each new image $i$ maximizing $\sum_j\omega_j[K_{ij}-c_j]_+$, where $c_j$ is the best coverage from any selected image. Use the original binary ball or raw Gaussian kernel with bandwidth one. Update coverage immediately, keep the weights fixed for 100 selections, label the batch and repeat. Evaluate each method with the unchanged raw-feature MLP and 1NN on its own labels.
""")
    elif study == "Neighborhood signal in MaxHerding":
        st.markdown(r"""
1. Normalize every eligible training feature $z_j$ and compute their average $\mu$. Let $m_j$ be the mean of its 13 closest other eligible images by cosine similarity.
2. Compute one covariance $C=\operatorname{Cov}(z_j-m_j)$ over the training pool. Floor each eigenvalue at one millionth of their mean.
3. MaxHerding gives each target weight one. **Change only this weight.** Let $s_j=(m_j-\mu)^\top C^{-1}(m_j-\mu)$ and $\omega_j=s_j/\operatorname{mean}(s)$. The global control uses $\operatorname{Cov}(z_j)$ instead. The single-image control replaces $m_j$ by $z_j$ only in $s_j$.
4. Start with zero coverage $c_j$. Choose the available $i$ maximizing $\sum_j\omega_j[K_{ij}-c_j]_+$ and update $c_j=\max(c_j,K_{ij})$. Use the original raw $K_{ij}=\exp(-\|z_i-z_j\|^2)$ throughout.
5. Label each batch of 100 once. Score the same raw-feature MLP and 1NN using all labeled images. No prototype classifier enters these scores.
""")
    elif study == "Background-adjusted classifier margin":
        st.markdown(r"""
1. Start every run with the same 100 ordinary MaxHerding labels. Fit the original calibrated acquisition classifier to each method's own labeled set. Sort its probabilities for each target as $p_1\ge p_2\ge\cdots\ge p_C$.
2. U-Herding gives this target weight $1-(p_1-p_2)$. **Change only the weight** to $\omega=2(p_2-r)/(p_1+p_2-2r)$, where $r$ is the average probability of the remaining classes. Use 1 on an all-class tie. The top-two control sets $r=0$.
3. Keep these weights fixed for the next 100 images. Greedily maximize $\sum_j\omega_j[K_{ij}-c_j]_+$ with the original raw Gaussian kernel at bandwidth 1. Update coverage after each choice.
4. Label all 100 once, keep every labeled image and repeat. Each method uses the same original MLP and 1NN for testing. The first batch is a required tie with the replayed parent.
""")
    elif study in ("ProbCover · 95% purity radius","ProbCover · exploratory radius"):
        st.markdown(r"""
1. Fix one radius per feature bank, before comparing any weights. The **95% purity** setting uses the largest radius where at least 95% of balls contain just one k-means cluster. It gives 0.50 for both CIFAR encoders and 0.65 for ImageNet50. The **exploratory** setting maximizes plain ProbCover's mean clean test 1NN accuracy from 100 to 1,400 labels. It gives 0.60 for CIFAR-100 BYOL, 0.65 for SimCLR and 0.85 for ImageNet50 BYOL. This uses test labels and cannot confirm generalization.
2. Each arm selects the same 100 images from zero labels with ordinary ProbCover. For later batches define $I_j$ as the set of available centers whose ball would newly cover $j$. Let $N_j$ contain the 13 closest other eligible training images.
3. **Plain ProbCover** gives one vote to each uncovered image. **Shared coverage** replaces this with $\frac{1}{13}\sum_{t\in N_j}|I_j\cap I_t|/|I_j|$, or zero for empty $I_j$. A center drawn uniformly from $I_j$ is more useful if it also covers nearby targets.
4. **Votes from isolated images** starts from plain ProbCover. When only image $j$ can cover itself, split its one vote equally among uncovered members of $N_j$ that have another possible center. If there are none, keep the vote at $j$. Two recipients each get half an extra vote.
5. Maximize the sum of the chosen votes over newly covered targets in the original ball, update coverage after each selection, and recompute weights every 100 images. Label the chosen 100 exactly once. Train the same original MLP and cosine 1NN on all labeled images.
""")
    elif study == "Shared coverage in ProbCover":
        st.markdown(r"""
**The single change is how much an uncovered image votes.** Two nearby targets deserve more weight if the same new center could cover both.

1. Start from the same frozen unit features. Construct a ball around every image containing all images at Euclidean distance below $0.65$. Select the first 100 exactly as ProbCover does. Label them once.
2. At the start of each new batch, let $I_j$ be the set of still available images whose ball could newly cover target $j$. For a covered target this set is empty. Find the 13 closest **other training images** $N_j$ to $j$, regardless of label status or ball radius.
3. Plain ProbCover gives every uncovered target weight 1. **Replace that weight** with
$$\omega_j=\frac{1}{13}\sum_{t\in N_j}\frac{|I_j\cap I_t|}{|I_j|}.$$
   Use zero for an empty set. Imagine choosing a center that covers $j$ at random. The weight is the probability that it also newly covers a random neighbor of $j$. The independent-center control picks the center from all remaining candidates, so it averages $|I_t|/(N-|L|)$ instead.
4. If $I_j=\{A,B\}$ and two illustrative neighbors have sets $\{A\}$ and $\{A,B\}$, the vote is $(1/2+2/2)/2=0.75$.
5. Pick the center with the largest sum of votes from still-uncovered targets in its ball. Drop newly covered targets immediately. Keep the weights fixed for 100 choices, falling back to ordinary counts if all gains vanish. Label the batch once, recompute the weights and repeat. Fit the same 300-epoch MLP on **all** selected labels for every arm. The second evaluation uses raw 1NN.

**Actual selection 101 on CIFAR-100 SimCLR.** Both runs have exactly the same first 100 images. Image 1568 covers 28 new targets worth 13.73 votes. Image 30993 covers 23 new targets worth 21.78 votes. Plain ProbCover selects 1568 and shared coverage selects 30993. At budget 400, the sets have 246 images in common and each contains 154 images absent from the other.
""")
    elif study == "Shared thresholds in MaxHerding":
        st.markdown(r"""
1. Take the ordinary first 100 MaxHerding images. Write $K_{ij}=\exp(-\|z_i-z_j\|^2)$ and $C_j=\max_{a\in L}K_{aj}$. A candidate $i$ improves a target $j$ at thresholds in $(C_j,K_{ij}]$, with length $[K_{ij}-C_j]_+$.
2. **Replace the unit weight.** Draw a center and threshold uniformly over this available area for $j$. The weight is the probability of covering a random one of the 13 closest other training images $t$ at that same threshold.
$$\omega_j=\frac{\sum_{t\in N_j}\sum_i [\min(K_{ij},K_{it})-\max(C_j,C_t)]_+}{13\sum_i [K_{ij}-C_j]_+}.$$
3. With a single center and neighbor, intervals $(0.4,0.8]$ and $(0.6,0.9]$ have overlap $0.2$ and weight $0.2/0.4=0.5$. The count control only asks if that center helps both, giving 1. Use zero for no remaining gain.
4. Freeze the weights for 100 choices. Maximize $\sum_j \omega_j[K_{ij}-C_j]_+$ and update coverage after each pick. Label all 100 once. The original 300-epoch classifier and 1NN train on all selected labels.
""")
    elif study == "Isolated images in ProbCover":
        st.markdown(r"""
1. Use the original radius $0.65$ on unit features and the ordinary first 100 ProbCover labels. At each later batch start, give each uncovered target one vote. An **isolated** image is inside only its own ball. On ImageNet50 that holds for 38,349 of the 57,847 eligible images.
2. **Move the votes of isolated targets.** Among the 13 nearest other training images of an isolated target $t$, keep the uncovered images that are inside at least one other image's ball. Call these $S_t$. If the set is empty, keep the vote at $t$. Otherwise give each recipient $1/|S_t|$ of the vote. In the control, recipients may themselves be isolated.
3. Let $D$ be the targets that moved their votes. For uncovered $j$ use $\omega_j=1-\mathbf{1}[j\in D]+\sum_{t\in D:j\in S_t}1/|S_t|$. If one isolated image splits its vote between two neighbors with no other incoming votes, the three weights become $0,\ 1.5,\ 1.5$.
4. Choose the center with the greatest sum of votes inside its ball from still-uncovered images. Mark only the actual ball covered. A vote gives no extra label or coverage. Repeat for 100 choices with fixed weights, get the labels, then recompute. Use all labels with the same original MLP and 1NN.
""")
    elif study == "Underrepresented targets":
        st.markdown(r"""
1. Use each original selector's first 100 images. From the eligible unit training features form $K_{ij}=\exp(-\|z_i-z_j\|^2)$. Center each row by its own average, giving $A_{ij}=K_{ij}-\frac{1}{N}\sum_t K_{it}$.
2. At a batch start compare the mean of column $j$ over all $N$ images with its mean over the $m$ labeled images. Let $d_j$ be the first minus the second, and $v_j=\frac{N-m}{m(N-1)}\operatorname{Var}_i(A_{ij})$. This is the variance of the mean for a random sample of size $m$ without replacement.
3. **Replace the unit vote** by $\omega_j=1+d_j|d_j|/(d_j^2+v_j)$. A deficit of two standard deviations gives $1.8$, an excess of two gives $0.2$, and a constant column gives 1. The control reverses the sign of the adjustment.
4. Keep the weights fixed for each 100 choices. ProbCover sums votes for newly covered targets inside its usual radius. MaxHerding sums each vote times the positive gain in Gaussian similarity. Update coverage after each pick, then label all 100. Evaluate every selected label. This study began with 1NN. Missing MLP scores are unmeasured.
""")
    elif study == "Local dimension":
        st.markdown(r"""
1. Measure distances from each eligible image $j$ to its 13 closest other training images. Denote the sorted nonzero distances by $d_1,\dots,d_{13}$.
2. **Replace each unit vote** by $\omega_j=\frac1{12}\sum_{r=1}^{12}\log(d_{13}/d_r)$. Under a local power law this estimates the inverse of the dimension. It favors neighborhoods with low estimated dimension. If every inner distance is half the outer distance, the weight is $\log 2$.
3. Keep those weights fixed throughout acquisition. ProbCover sums them over newly covered targets. MaxHerding multiplies each target's positive gain in Gaussian similarity by its weight. Update coverage after every selection, label batches of 100 and evaluate all labels with the same original MLP and 1NN.
""")
    elif study == "Uncertainty a label can resolve nearby":
        st.markdown(r"""
1. Start with the original parent's first 100 labeled images. Train its calibrated acquisition classifier using the labels seen so far. Let $p_j(c)$ be its probability of class $c$ for training image $j$. For each image, find its 13 closest other eligible training images.
2. For each neighbor $t$, calculate its uncertainty $e_t=1-\max_c p_t(c)$ and how much its class probabilities differ from $j$'s, $d_{jt}=\frac12\sum_c\lvert p_t(c)-p_j(c)\rvert$. **Give target $j$ weight $\omega_j=\frac1{13}\sum_t\max(0,e_t-d_{jt})$.** This estimates how much the neighbor could gain by copying $j$'s label if their labels agree as often as those probabilities allow.
3. Example with two neighbors. Image $j$ predicts $(0.6,0.4)$. A neighbor predicting $(0.5,0.5)$ contributes $0.5-0.1=0.4$. A neighbor predicting $(0.1,0.9)$ contributes zero. Their average is 0.2. The point-only control would give $j$ weight 0.4 and the neighbor-only control would give it $(0.5+0.1)/2=0.3$.
4. Select the next 100 with the original coverage gain $\sum_j\omega_j[K_{ij}-C_j]_+$ where $C_j$ is the best current similarity. ProbCover uses its radius indicator. Full-pool herding uses its original Gaussian. Update coverage after each choice. Obtain the 100 ordinary observed labels, refit the classifier, and repeat. Each arm trains the same final evaluator on all its own labeled images.
""")
    elif study == "Neighborhood agreement with a shared classifier":
        st.markdown(r"""
1. Label images with either original ProbCover or MaxHerding. In the **candidate**, make the same feature-only provisional selection before each batch. Give each target one vote for itself and one for every one of its 13 closest neighbors that shares its proposed center. Divide by 14. Use these votes for the real selection. Plain ProbCover and MaxHerding count each target once.
2. Freeze each method’s actual labeled set, noise draw and class observations. Give **every acquisition** the same class prototype classifier. The first score uses the local feature covariance and the second uses the global covariance. Each transform uses eligible training features alone.
3. In either transform, replace each class by the unit sum of its labeled feature vectors. Predict the class whose vector has the largest cosine with the test feature. Each selected classifier is identical for candidate and reference. Their labeled images can differ.
4. Choose **Best of six with the same classifier** to isolate the effect of selection. The eight original classifiers and the broader graph comparisons show how the complete systems compare. The separate provisional-neighborhood study contains the original MLP and raw 1NN results.
""")
    elif study == "Local benefit of adding labels":
        st.markdown(r"""
1. Start with 100 ordinary ProbCover labels. For each labeled image $i$, hide its own label. Predict it from the closest other labeled image, then from a uniformly sampled half of those images. Average the second prediction over all such halves. The exact probability that neighbor of rank $r$ is used is $\binom{m-r}{k-1}/\binom{m}{k}$ for $m$ other images and $k=\lfloor m/2\rfloor$.
2. Let $W_i$ be the probability that using all the neighbors corrects an error, and $D_i$ the probability that it introduces an error. Compare both predictions with $i$’s observed label. Every currently unlabeled target $j$ looks up its 13 closest labeled images, $N(j)$.
3. **Give target $j$ weight $\omega_j=(1+\sum_{i\in N(j)}W_i)/(1+\sum_{i\in N(j)}D_i)$.** Two expected corrections and half an expected new error give $3/1.5=2$. Original ProbCover gives one vote. The ablation takes the same measured corrections and losses and moves them randomly among the labeled locations.
4. Run ordinary ProbCover with the weighted votes, updating coverage after each pick. Obtain the next 100 labels together. Repeat, then evaluate the original MLP and 1NN on the clean test set.
""")
    elif study == "Neighborhood agreement inside Netta’s NPC":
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
        if "winning_reference" not in part:
            part["winning_reference"] = part.reference
        mapping={"strongest_three":"best_three", "strongest_paper":"best_six", "signed_peer":"peer_signed", "rescue_peer":"peer_rescue"}
        for field in ["candidate","reference","winning_reference"]:
            part[field] = part[field].replace(mapping)
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    def names(key):
        if key.startswith("native_"):
            return NAMES.get(key[7:],key[7:])+" · native classifier"
        return NAMES.get(key,key)
    l, r = st.columns(2)
    banks = [b for b in ("byol","simclr","imagenet50","fresh_simclr","stl") if b in set(rows.bank)]
    bank = l.selectbox("Feature bank",banks,format_func=names,key="cov_recent_bank")
    rows = rows[rows.bank.eq(bank)]
    candidates = [k for k in NAMES if k in set(rows.candidate)]
    own_default = study in ("ProbCover · 95% purity radius", "ProbCover · exploratory radius",
                            "Neighborhood signal in MaxHerding", "Background-adjusted classifier margin",
                            "Prototype regret in acquisition", "Adjusted margin across selectors",
                            "One weight across both kernels", "Changing only the first 100 images")
    suffix = "_"+STUDIES[study][0] if own_default else ""
    candidate = r.selectbox("Acquisition method",candidates,format_func=names,key="cov_recent_method"+suffix)
    rows = rows[rows.candidate.eq(candidate)]
    l, r = st.columns(2)
    shared = study == "Neighborhood agreement with a shared classifier"
    first_ref = "best_six_shared" if shared else ("paired_npc" if candidate == "agreement_npc" else "best_three")
    if study == "Neighborhood signal in MaxHerding":
        first_ref = "maxherding"
    if study == "Background-adjusted classifier margin":
        first_ref = "uherding_replay"
    if study == "Prototype regret in acquisition":
        first_ref = "probcover" if candidate.endswith("_pc") else "uherding"
        st.caption("The prototype affects selection only. The MLP screen uses 100, 400, 800 and 1,400 labels. The first 100 are shared with the parent.")
    if study == "Adjusted margin across selectors":
        first_ref = "probcover" if candidate.endswith("_pc") else "paired_margin"
        st.caption("The MLP screen uses 100, 400, 800 and 1,400 labels. The 1NN curve uses all 14 budgets. Only measured results appear.")
    if study == "One weight across both kernels":
        first_ref = "probcover" if candidate.endswith("_pc") else "uherding"
        st.caption("The first 100 are unchanged. Compare with the single factors to check what the product adds. Each kernel keeps its original geometry.")
    if study == "Changing only the first 100 images":
        first_ref = "shared_pc" if candidate == "seed_shared_pc" else "probcover"
        st.caption("The gain at 100 was already known before this test. Check the later budgets separately.")
    if study == "ProbCover · 95% purity radius":
        first_ref = "pc_calibrated"
        st.caption(f"95% purity radius · {0.65 if bank=='imagenet50' else 0.50:.2f} for both arms.")
    if study == "ProbCover · exploratory radius":
        first_ref = "unit_tuned"
        st.caption(f"Radius {rows.radius.iloc[0]:.2f} in both arms. Chosen on clean test 1NN. Exploratory comparison only.")
    references = [k for k in (first_ref,"best_three","best_eight",*NAMES) if k in set(rows.reference)]
    ref = l.selectbox("Paired reference",list(dict.fromkeys(references)),format_func=names,key="cov_recent_reference"+suffix)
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
    if shared:
        metrics = (("local","Class prototypes · local covariance"),("global","Class prototypes · global covariance"))
    for metric, label in metrics:
        block = rows[rows.metric.eq(metric)].sort_values("budget")
        st.markdown(f"**{label}**")
        if block.empty:
            st.caption("No paired scores for this classifier and setting yet.")
            continue
        if block.budget.duplicated().any():
            raise ValueError("Multiple scores for the same displayed budget")
        st.caption(f"{int(block.delta_pp.gt(0).sum())}/{len(block)} wins · {block.delta_pp.mean():+.2f} pp mean gain")
        frame = block.set_index("budget").rename_axis("Labeled images")
        if study == "Changing only the first 100 images":
            later = block[block.budget.gt(100)]
            if len(later):
                st.caption(f"After the first batch · {later.delta_pp.gt(0).sum()}/{len(later)} wins · {later.delta_pp.mean():+.2f} pp mean gain")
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
