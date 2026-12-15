# What fraction of a target's remaining gain can we recover?

Keep the complete MaxHerding kernel, first 100 labels, classifier, all annotations and full greedy updates. Alter only the target weight. Let C_j be the largest Gaussian similarity to a labeled center at the start of the current batch. Let D_j be the number of 13 peers disagreeing with the label on the nearest selected image, as in [closer votes](NOISE_TRANSFER.md). The primary weight is D_j/(1−C_j). The three controls are 1 (MaxHerding), D_j alone, and 1/(1−C_j) alone. Set the normalized weight to zero for saturated targets, which have zero marginal gain for every candidate. All weights are fixed within the batch. No radius, rejection or access to clean labels.

The standard greedy step is sum_j omega_j [K_ij − best_j]+ with best_j updated after each pick. Summing the normalized gains over a batch gives each target D_j times the fraction of the initial residual that was removed. A target can contribute at most D_j. A nearest labeled example might already be very close but carry the wrong class. This rule can give a full vote to such a target. The earlier risk normalization divided by the mean over potential alternatives. This normalization uses the actual attainable maximum, given that each image can represent itself.

Before looking at the results, fix the initial three banks, 20 budgets and all 29 conditions, including full-vector checks and paired fixed human annotations. Predict larger 1NN gains under symmetric noise. Evaluate asymmetric, clean and human separately. Use the strongest of three at each of the 14 primary budgets including all fixed ProbCover controls from GRID.md. Compare with ordinary disagreement, the matched MaxHerding parent, NPC with retained labels and all controls. The same 12/14 and +0.5 pp per setting criterion applies. Require exact replay of all 2,000 MaxHerding indices before scoring the other arms.

## Matched result

The normalized disagreement weight wins 149/168 over the matched MaxHerding parent (+3.92 pp) on symmetric 20–50% noise with 1NN. Compared with disagreement alone it wins 134/168 (+0.81 pp). The difference comes from changing omega alone. MaxHerding with disagreement alone wins 146/168 (+3.11 pp) over MaxHerding. Inverse gap alone wins 118/168 (+0.53 pp). The two together are the strongest of these Gaussian weights on symmetric noise.

| Feature bank under symmetric noise | vs. MaxHerding | vs. disagreement alone | vs. strongest three | vs. all controls |
|---|---:|---:|---:|---:|
| CIFAR BYOL | 52/56 +3.62 | 46/56 +0.72 | 15/56 −2.06 | 0/56 −11.58 |
| CIFAR SimCLR | 46/56 +2.55 | 50/56 +1.12 | 44/56 +1.26 | 0/56 −7.83 |
| ImageNet50 BYOL | 51/56 +5.60 | 38/56 +0.59 | 49/56 +3.92 | 46/56 +2.29 |

Against the strongest three this remains a partial success with 108/168 (+1.04) on symmetric data. On asymmetric data it wins 47/168 (−1.22), on human labels 3/28 (−1.85) and on clean data 0/42 (−4.01). The [ProbCover-based disagreement rule](NOISE_TRANSFER.md) beats this method by 2.50 pp on the same symmetric benchmarks.

Run relative_gain.py byol simclr imagenet50 with the pinned original Gaussian continuations, then relative_report.py. The code checks all 2,000 MaxHerding indices and the annotation and first-batch digests before reporting. The 1,740 complete 1NN observations are in relative_grid.csv. See test_relative_gain.py for a dense test of the batch objective. The MLP transfer check on the Closer votes page is specific to its two ProbCover variants.
