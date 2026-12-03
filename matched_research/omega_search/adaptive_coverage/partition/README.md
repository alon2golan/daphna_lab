# Cluster proportions as MaxHerding target weights

Freeze one partition of the 45,000 eligible BYOL training features using seed-zero spherical k-means++ and 100 clusters (the known number of CIFAR-100 fine classes). The partition receives neither the training annotations nor validation/test features or labels. At each clustering iteration assign each unit feature to its closest unit center by cosine similarity and renormalize the mean of each group. Stop at stable assignments or 300 iterations. The fixed partition is shared across both arms and all noise conditions.

### One change to the reference

Both arms begin with the same first 100 purchases as MaxHerding. At the start of each subsequent 100-query batch, let $n_g$ be the number of pool images in cluster $g$, $\ell_g$ the purchases in that cluster, $m$ the total purchases, and $G=100$. Smooth the measured purchase share as $q_g=(\ell_g+1)/(m+G)$. Every target in group $g$ gets weight $\omega_j=\pi_g/q_g$.

| Arm | Desired cluster share $\pi_g$ |
|---|---|
| Population proportions | $n_g/45000$ |
| Equal cluster proportions | $1/G$ |

The ratio has a first-order interpretation. Transferring an infinitesimal amount of purchase-frequency mass from group $h$ to $g$ reduces the cross-entropy $-\sum_k \pi_k\log q_k$ at rate $\pi_g/q_g-\pi_h/q_h$. We give higher coverage weight to groups where this rate is large. One purchase can cover targets in several groups and weights stay fixed throughout a 100-image batch, so this describes the target weight rather than an exact acquisition objective for cluster counts.

For candidate $i$, target $j$, current acquired or batch-selected set $L$, and original Gaussian similarities $K$, acquire the candidate maximizing $\sum_j\omega_j[K(j,i)-\max_{a\in L}K(j,a)]_+$. Update coverage after each choice. MaxHerding uses $\omega_j=1$. All acquired observations train the native 300-epoch MLP and cosine 1NN. For example, if cluster $g$ has 4% of the pool and 2% of smoothed purchases, its targets have weight 2 in the population arm and 0.5 in the equal-share arm.

### Comparison and scope

No acquired **label values** enter these weights. Consequently each method's exact 2,000-image acquisition order is shared across clean labels, the official fixed CIFAR-100N human vector, and all eight synthetic symmetric/asymmetric noise settings (20–50%). Trainers use only the actual observed labels on that history. Human fine-label and clean-bank order are verified before subsetting. Both readouts use the original clean 10,000-image test set. The sparse continuation of the full kernel uses the audited MaxHerding geometry and is checked against all 100 original dense acquisitions and gains at 400→500 for each arm. Frozen acquisition order and per-budget observed membership fingerprints substantiate the matched readouts. Reusing an acquisition order across annotation conditions does not give independent acquisition replications.

Primary comparison covers every 100 labels from 400 to 2,000 with the native MLP, paired against original MaxHerding, lab U-Herding, and previous 1+u in all ten settings. Base neighbor JS and 1NN are additional comparisons. The full-study threshold is an average advantage of at least 0.5 percentage points against each primary reference in a condition and strict simultaneous wins at 14 of its 17 budgets. Broad success covers clean and both noise families, with human data reported separately. A reduced-pool exploratory signal requires native and fresh replication before promotion.

[MaxHerding (Bae et al., ECCV 2024)](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11051_ECCV_2024_paper.php) supplies the native greedy objective. [TypiClust (Hacohen et al., ICML 2022)](https://proceedings.mlr.press/v162/hacohen22a.html) motivates using clusters to encourage diversity in low-budget active learning. TypiClust chooses typical examples from uncovered clusters and changes the number of clusters with budget. Here a single fixed partition assigns continuous weights to targets inside MaxHerding; every unlabeled image remains eligible on every step.

To reproduce on the pinned lab checkout, place the three Python/shell runner files and submit.sh in the study directory used by job.sh. submit.sh schedules the clustering once, two CPU acquisitions, and the two matched sets of ten native classifier trajectories as dependent jobs. The worker imports the previous all-label classifier replay and verified sparse selector from their original study directories. Run job.sh collect afterward and use score.py on the exported accuracy.csv alongside the original reference export.

### Static cluster-size ablation and reduced-pool results

To distinguish equal cluster mass from acquisition-count feedback, the static control assigns each target weight $N/(G n_g)$. This makes each cluster's total target weight $N/G$ and removes the purchased-count correction. It uses the same partition, kernel objective, first purchases, native sparse/dense check, budgets, and head training. Run submit_static.sh after the primary geometry is ready. Its neural readout is in static_accuracy.csv. Unit features, observed labels, all purchased indices, clean test labels and original seed are shared for each paired comparison.

Two previously frozen 5,000-image cohorts (20261221 and 20261222) provide a secondary 1NN pilot. Both come from the original 45,000 eligible features, each with its own synthetic draws and the same official human vector. For each arm and pool see small_<seed>.csv and static_<seed>.csv. On clean annotations the equal-share rule beat Max by 0.65 pp on average and old 1+u by 1.33 pp; across all ten conditions its gains were 0.40 and 0.20 pp. The static rule's clean gains were 0.69 and 1.37 pp and its all-condition gains were 0.27 and 0.07 pp. The native 45,000-pool 1NN study failed to reproduce the clean equal-share gain over Max (0.02 pp). These cohorts use different acquisition fractions from the 45,000-image experiment.

The complete original-head static ablation averaged −0.14 vs MaxHerding, −0.57 vs U-Herding and −0.51 vs 1+u over the 170 primary pairs. Symmetric 50% had mean gains above 0.5 versus each, but only 8/17 simultaneous wins. It met the native criterion in zero of ten conditions. See static_native_summary.csv for both classifiers and every condition.

Both asymmetric-20 cluster arms stalled on the identical first-budget training. After checking that the shared training log had stopped at the first epoch, the original worker's training key, purchase and observed-label membership, saved model hash, and saved predictions hash were matched to the completed static ablation. The unfinished log was retained and that verified cache entry reused. Subsequent budgets use each arm's actual acquired trajectory normally; the shared 100-label warm start is outside the primary scoring window. warm_start_recovery.json records the exact identities.

### Full native classifier results

Population-share weighting at asymmetric 30%, 40% and 50% averaged +1.13/+1.31/+1.04 pp vs MaxHerding, +1.26/+0.64/+1.40 vs lab U-Herding and +0.87/+0.88/+0.89 vs old 1+u. Simultaneous strict wins were 17, 11 and 12 of 17 budgets. Asymmetric 20% had only two simultaneous wins and lost 0.40 to old 1+u. Across all four asymmetric rates, the three mean deltas were +0.94/+0.99/+0.56, with 42/68 simultaneous wins. Across the full ten conditions, the three means were +0.10/−0.33/−0.27 and just 42/170 joint wins. Only asymmetric 30% passed the primary per-condition neural gate; clean and human both missed. The independent annotation check is documented in confirmation/. Equal-share weighting averaged +0.40/−0.04/+0.02 and passed no condition. All 400 matched native checkpoints appear in accuracy.csv and all 17-budget comparisons in summary.csv.
