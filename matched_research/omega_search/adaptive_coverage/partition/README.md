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

Primary comparison covers every 100 labels from 400 to 2,000 with the native MLP, paired against original MaxHerding, lab U-Herding, and previous 1+u in all ten settings. Base neighbor JS and 1NN are additional comparisons. We screen for a mean gain above 0.5 percentage points with strictly more than half of paired budgets won against each primary reference in a prespecified broad domain (clean, human, all symmetric or all asymmetric) or across the full grid. Subsequent fresh draws or pools are needed before promoting an exploratory winner.

[MaxHerding (Bae et al., ECCV 2024)](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11051_ECCV_2024_paper.php) supplies the native greedy objective. [TypiClust (Hacohen et al., ICML 2022)](https://proceedings.mlr.press/v162/hacohen22a.html) motivates using clusters to encourage diversity in low-budget active learning. TypiClust chooses typical examples from uncovered clusters and changes the number of clusters with budget. Here a single fixed partition assigns continuous weights to targets inside MaxHerding; every unlabeled image remains eligible on every step.

To reproduce on the pinned lab checkout, place the three Python/shell runner files and submit.sh in the study directory used by job.sh. submit.sh schedules the clustering once, two CPU acquisitions, and the two matched sets of ten native classifier trajectories as dependent jobs. The worker imports the previous all-label classifier replay and verified sparse selector from their original study directories. Run job.sh collect afterward and use score.py on the exported accuracy.csv alongside the original reference export.
