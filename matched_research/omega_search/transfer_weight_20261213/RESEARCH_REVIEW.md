# Can one target weight improve two acquisition methods?

**Shared Prototype Regret wins 74/84 clean comparisons with its own parent for +1.01 percentage points on average.** There are 6 ties and 4 losses. Each comparison averages the paired differences for one dataset, encoder, selector and budget across training seeds 1–3. The pilot is excluded.

The [frozen check](VALIDATION.md) requires at least 8 wins in 14 budgets and a gain of at least 0.50 percentage points on every clean setup. Seed 3 clears 6/6 comparisons. The mean of seeds 1–3 clears 6/6.

**SOTA remains unproven.** Against the strongest of four methods at each budget and seed, 2/6 comparisons clear 12 wins and 0.50 points on seed 3 and 2/6 on the three-seed mean. Neither fixed selector clears the requirement on all three banks with replication. Radius tuning used pilot test accuracy and all runs reuse the same test images.

## Clean labels with the original evaluation MLP

Cells give strict wins / budgets (mean accuracy change in percentage points). The original classifier trains for 300 epochs on every labeled image in the current set. All curves start at 100 and end at 1,400 in steps of 100. The common first batch counts as a tie. The budgets share images and are correlated.

Each row applies the same new weight to the named selector. The last column takes the best of the four individual references **before** averaging over seeds. This is a demanding comparison since a different reference can win each time.

| Data and encoder | Selector with shared regret | Mean accuracy | vs ProbCover | vs MaxHerding | vs U-Herding full pool | vs U-Herding released | vs best of four |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | ProbCover | 56.23% | 13/14 (+0.73) | 14/14 (+3.66) | 14/14 (+3.29) | 14/14 (+3.50) | 13/14 (+0.73) |
| CIFAR-100 BYOL | MaxHerding | 53.90% | 0/14 (-1.61) | 13/14 (+1.33) | 13/14 (+0.96) | 13/14 (+1.17) | 0/14 (-1.61) |
| CIFAR-100 SimCLR | ProbCover | 46.08% | 13/14 (+0.90) | 14/14 (+1.54) | 14/14 (+1.45) | 14/14 (+1.85) | 13/14 (+0.78) |
| CIFAR-100 SimCLR | MaxHerding | 45.78% | 12/14 (+0.59) | 13/14 (+1.24) | 13/14 (+1.15) | 14/14 (+1.55) | 12/14 (+0.47) |
| ImageNet50 BYOL | ProbCover | 82.18% | 12/14 (+0.91) | 11/14 (+1.05) | 4/14 (-0.14) | 6/14 (-0.19) | 2/14 (-0.54) |
| ImageNet50 BYOL | MaxHerding | 82.10% | 10/14 (+0.83) | 10/14 (+0.97) | 7/14 (-0.22) | 8/14 (-0.26) | 3/14 (-0.62) |

**Best clean result.** The ProbCover version clears the four-reference threshold on both CIFAR-100 encoders, winning 13 of 14 budgets on each. On ImageNet50 it improves the same-radius parent but loses to both forms of U-Herding on average. The most defensible finding is that a common target weight improves two established selectors across banks when using the original MLP.
## What changes in the algorithm?

1. Start with an empty labeled set and coverage $C_j=0$. ProbCover uses $K_{ij}=1$ inside its ball and zero outside. MaxHerding uses $K_{ij}=\exp(-\|z_i-z_j\|^2)$ on normalized features. Keep the parent's first 100 selections with unit weights.
2. At each later batch, fit the calibrated acquisition MLP on the labeled images to obtain class probabilities $p_j$. Form one center per observed class in the fixed, partially whitened feature space. Assign each of the 13 closest other training images to its nearest center. Their class fractions are $q_j$. No extra labels are requested.
3. **Change only the target weight.** Set $R_j=\max_c q_j(c)-p_j^\top q_j$. This is how much more often a draw from the classifier would disagree with the local votes than always predicting their most common class. Let $S_j$ be the fraction of possible coverage improvements to $j$ that also improve a random neighbor at the same similarity level. Use $\omega_j=S_j R_j$ instead of 1. The ablation below drops $S_j$.
4. Freeze weights for the batch. Pick the available image $i$ maximizing $\sum_j\omega_j[K_{ij}-C_j]_+$, with $[x]_+=\max(0,x)$. Update $C_j\gets\max(C_j,K_{ij})$ immediately after each pick. After 100 picks label the batch once, train the same evaluation MLP and repeat.

Suppose 10 of 13 votes say cat and three say dog, while the classifier gives cat probability 0.3. Then $R=(10-10(0.3)-3(0.7))/13=0.377$. At $S=0.75$ the weight is 0.283. A ProbCover candidate helping two such targets scores 0.566, beating another helping three easy targets of weight 0.10. Unit weights choose the second candidate.

**Cost.** The neighbor list and the feature-by-feature covariance can be cached per training bank. The new selector adds an acquisition MLP fit and prototype assignments before each of the 13 later batches. Sharing also requires intersecting the remaining coverage improvements with those of 13 neighbors. Dropping that calculation leaves the same regret score. No change to the annotation budget or evaluation classifier.

With nonnegative weights fixed during a batch, coverage can only rise. Every marginal gain therefore stays fixed or decreases. This is the diminishing-returns property of the coverage objective. It gives no test accuracy guarantee. [Full formula and implementation](README.md) · [Scoring alternatives](VOTE_PROTOCOL.md).

## Is the sharing calculation worth it?

Seeds 1 and 2 only. The unshared version replaces $S_jR_j$ with $R_j$. A positive last cell favors keeping the factor. The thresholds were fixed separately in [the ablation plan](ABLATION.md).

| Data and encoder | Labels | Parent | Regret vs parent | Shared vs parent | Regret vs best four | Shared vs regret |
| --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | Clean | ProbCover | 12/14 (+0.52) | 13/14 (+0.76) | 12/14 (+0.52) | 10/14 (+0.24) |
| CIFAR-100 BYOL | Clean | MaxHerding | 13/14 (+1.51) | 13/14 (+1.39) | 2/14 (-1.46) | 4/14 (-0.13) |
| CIFAR-100 SimCLR | Clean | ProbCover | 11/14 (+0.26) | 13/14 (+0.85) | 10/14 (+0.15) | 13/14 (+0.59) |
| CIFAR-100 SimCLR | Clean | MaxHerding | 13/14 (+0.75) | 13/14 (+1.28) | 10/14 (+0.02) | 12/14 (+0.52) |
| ImageNet50 BYOL | Clean | ProbCover | 12/14 (+1.05) | 12/14 (+0.85) | 3/14 (-0.35) | 3/14 (-0.21) |
| ImageNet50 BYOL | Clean | MaxHerding | 12/14 (+1.60) | 10/14 (+1.08) | 8/14 (+0.04) | 2/14 (-0.52) |
| CIFAR-100 BYOL | Human | ProbCover | 12/14 (+1.06) | 12/14 (+1.66) | 12/14 (+0.45) | 10/14 (+0.60) |
| CIFAR-100 BYOL | Human | MaxHerding | 13/14 (+1.32) | 10/14 (+0.35) | 7/14 (-0.45) | 1/14 (-0.97) |
| CIFAR-100 SimCLR | Human | ProbCover | 13/14 (+1.29) | 13/14 (+0.95) | 5/14 (+0.01) | 2/14 (-0.35) |
| CIFAR-100 SimCLR | Human | MaxHerding | 13/14 (+1.17) | 13/14 (+1.16) | 11/14 (+0.52) | 5/14 (+0.00) |

The simpler regret score won 73/84 clean comparisons with its own parent for +0.95 points. Adding sharing to that score gave only +0.08 points overall. Its benefit depended on the encoder. It helped both selectors on SimCLR and hurt both on ImageNet50. This explains why the comparison with a unit weight alone is insufficient to justify the sharing calculation.
## Exploratory repeat of plain prototype regret on MaxHerding

The two earlier seeds favored the simpler method on ImageNet50. The third seed below was added **after seeing the reference scores**. It is separate from the frozen test above. All entries use the MLP unless marked 1NN. Both selectors still use their original first batch. A different method per dataset would need a selection rule tested on fresh data.

| Data and encoder | Labels | Seeds | vs ProbCover | vs MaxHerding | vs U-Herding full pool | vs U-Herding released | vs best four | 1NN vs MaxHerding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | Clean | 3 | 2/14 (-1.52) | 12/14 (+1.35) | 12/14 (+0.99) | 13/14 (+1.48) | 2/14 (-1.52) | 13/14 (+0.78) |
| CIFAR-100 SimCLR | Clean | 3 | 10/14 (+0.12) | 13/14 (+0.81) | 13/14 (+0.75) | 12/14 (+0.92) | 10/14 (-0.02) | 9/14 (+0.18) |
| ImageNet50 BYOL | Clean | 3 | 12/14 (+1.08) | 11/14 (+1.20) | 6/14 (-0.27) | 8/14 (-0.11) | 5/14 (-0.46) | 4/14 (-0.45) |
| CIFAR-100 BYOL | Clean | 1–3 | 2/14 (-1.48) | 13/14 (+1.46) | 12/14 (+1.09) | 12/14 (+1.30) | 2/14 (-1.48) | 13/14 (+0.74) |
| CIFAR-100 SimCLR | Clean | 1–3 | 10/14 (+0.13) | 13/14 (+0.77) | 13/14 (+0.68) | 13/14 (+1.09) | 10/14 (+0.01) | 10/14 (+0.30) |
| ImageNet50 BYOL | Clean | 1–3 | 12/14 (+1.32) | 12/14 (+1.46) | 11/14 (+0.28) | 10/14 (+0.23) | 7/14 (-0.13) | 3/14 (-0.49) |
| CIFAR-100 BYOL | Human | 3 | 8/14 (+0.01) | 13/14 (+1.14) | 13/14 (+0.80) | 11/14 (+0.28) | 8/14 (-0.64) | 13/14 (+1.66) |
| CIFAR-100 SimCLR | Human | 3 | 13/14 (+1.54) | 11/14 (+0.84) | 12/14 (+1.22) | 11/14 (+0.87) | 9/14 (+0.33) | 8/14 (+0.12) |
| CIFAR-100 BYOL | Human | 1–3 | 7/14 (+0.11) | 13/14 (+1.26) | 13/14 (+0.86) | 10/14 (+0.85) | 7/14 (-0.51) | 13/14 (+1.52) |
| CIFAR-100 SimCLR | Human | 1–3 | 13/14 (+1.72) | 13/14 (+1.06) | 13/14 (+1.09) | 12/14 (+1.80) | 11/14 (+0.46) | 11/14 (+0.41) |

Plain regret on MaxHerding gives **38/42 (+1.23)** over MaxHerding on clean data and 26/28 (+1.16) on CIFAR-100N. On ImageNet50 its gain over released U-Herding went from +0.40 on seeds 1–2 to −0.11 on seed 3. The three-seed mean beats each fixed reference individually, yet loses 0.13 points to the strongest reference selected separately at each budget and seed. The unshared version is a useful simpler alternative. Its lead over U-Herding is too small and variable for a SOTA claim.
## Do the same labels help a nearest-neighbor classifier?

The first column counts images in the new set that are absent from the parent's equally sized set. A pure reordering counts as zero. The 1NN classifier uses the same exact labeled sets as the MLP, with cosine similarity and no fitted classifier. The split at 400 labels is exploratory. Seeds 1–3 are averaged.

| Data and encoder | Parent | Different at 1,400 | MLP 100–400 | MLP 500–1,400 | 1NN all 14 |
| --- | --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | ProbCover | 695.0 | 3/4 (+0.63) | 10/10 (+0.77) | 3/14 (-0.23) |
| CIFAR-100 BYOL | MaxHerding | 772.0 | 3/4 (+0.96) | 10/10 (+1.47) | 13/14 (+0.71) |
| CIFAR-100 SimCLR | ProbCover | 649.7 | 3/4 (+0.72) | 10/10 (+0.97) | 6/14 (+0.01) |
| CIFAR-100 SimCLR | MaxHerding | 772.3 | 3/4 (+0.97) | 10/10 (+1.34) | 13/14 (+1.19) |
| ImageNet50 BYOL | ProbCover | 848.7 | 2/4 (+0.68) | 10/10 (+1.00) | 4/14 (-0.37) |
| ImageNet50 BYOL | MaxHerding | 979.0 | 0/4 (-0.70) | 10/10 (+1.64) | 0/14 (-1.46) |

At 500–1,400 labels the clean MLP results against the respective parents are **60/60 (+1.20)** on the three-seed mean. Counting individual seeds gives 176/180 (+1.20). All four losses on the averaged full curves occur on ImageNet50 at 200–400 labels. The 1NN results differ sharply, particularly for MaxHerding on ImageNet50.
## Confirmation on the third training seed

Each paired bootstrap resamples whole test images 10,000 times, keeping each image's 14 budgets together. Intervals condition on the fitted models. They exclude variation from training, method selection and radius tuning. Seed 3 is a fresh training and acquisition seed on the original test set.

| Data and encoder | Parent | vs parent | 95% interval vs parent (pp) | vs best of four |
| --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | ProbCover | 12/14 (+0.66) | +0.35 to +0.98 | 12/14 (+0.66) |
| CIFAR-100 BYOL | MaxHerding | 13/14 (+1.21) | +0.83 to +1.60 | 0/14 (-1.66) |
| CIFAR-100 SimCLR | ProbCover | 13/14 (+0.99) | +0.66 to +1.32 | 13/14 (+0.86) |
| CIFAR-100 SimCLR | MaxHerding | 13/14 (+1.16) | +0.73 to +1.57 | 12/14 (+0.33) |
| ImageNet50 BYOL | ProbCover | 12/14 (+1.03) | +0.44 to +1.60 | 2/14 (-0.51) |
| ImageNet50 BYOL | MaxHerding | 10/14 (+0.75) | +0.16 to +1.34 | 0/14 (-0.90) |

## Synthetic noise

Pilot seed 0 only. Each rate has one fixed annotation draw shared across methods. Each cell uses the original MLP. The last column compares against the best of four at every rate and budget. The four rates contribute equally. A single draw cannot establish robustness to noise.

| Noise | Data and encoder | Parent | 20% | 30% | 40% | 50% | vs parent | vs best of four |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Symmetric | CIFAR-100 BYOL | ProbCover | 12/14 (+1.04) | 5/14 (-0.54) | 1/14 (-0.78) | 9/14 (+0.57) | 27/56 (+0.07) | 26/56 (-0.05) |
| Symmetric | CIFAR-100 BYOL | MaxHerding | 12/14 (+0.67) | 6/14 (-0.07) | 13/14 (+2.29) | 13/14 (+1.56) | 44/56 (+1.11) | 8/56 (-1.74) |
| Symmetric | CIFAR-100 SimCLR | ProbCover | 12/14 (+1.22) | 11/14 (+0.33) | 11/14 (+0.50) | 4/14 (-0.72) | 38/56 (+0.33) | 38/56 (+0.22) |
| Symmetric | CIFAR-100 SimCLR | MaxHerding | 13/14 (+1.06) | 9/14 (+0.32) | 13/14 (+1.49) | 8/14 (-0.02) | 43/56 (+0.71) | 13/56 (-0.82) |
| Symmetric | ImageNet50 BYOL | ProbCover | 1/14 (-0.83) | 1/14 (-1.41) | 5/14 (-0.12) | 1/14 (-1.47) | 8/56 (-0.96) | 1/56 (-2.22) |
| Symmetric | ImageNet50 BYOL | MaxHerding | 12/14 (+2.40) | 12/14 (+1.79) | 9/14 (+1.13) | 2/14 (-1.31) | 35/56 (+1.00) | 19/56 (-0.99) |
| Asymmetric | CIFAR-100 BYOL | ProbCover | 6/14 (-0.05) | 8/14 (+0.35) | 10/14 (+0.59) | 13/14 (+1.68) | 37/56 (+0.65) | 36/56 (+0.59) |
| Asymmetric | CIFAR-100 BYOL | MaxHerding | 13/14 (+1.42) | 13/14 (+1.47) | 12/14 (+2.24) | 12/14 (+1.77) | 50/56 (+1.73) | 25/56 (-0.55) |
| Asymmetric | CIFAR-100 SimCLR | ProbCover | 13/14 (+1.00) | 7/14 (+0.03) | 11/14 (+0.61) | 9/14 (+0.34) | 40/56 (+0.50) | 36/56 (+0.07) |
| Asymmetric | CIFAR-100 SimCLR | MaxHerding | 13/14 (+1.16) | 13/14 (+1.16) | 11/14 (+0.87) | 7/14 (+0.14) | 44/56 (+0.83) | 16/56 (-0.74) |
| Asymmetric | ImageNet50 BYOL | ProbCover | 11/14 (+1.60) | 12/14 (+2.28) | 5/14 (-0.31) | 3/14 (-0.53) | 31/56 (+0.76) | 6/56 (-2.28) |
| Asymmetric | ImageNet50 BYOL | MaxHerding | 9/14 (+0.78) | 9/14 (+1.05) | 1/14 (-1.80) | 4/14 (-1.50) | 23/56 (-0.37) | 6/56 (-2.56) |

Across all three banks with 20–50% symmetric noise, the shared weight gives 73/168 (-0.18) against ProbCover and 122/168 (+0.94) against MaxHerding. The MaxHerding result is the more promising noisy-label lead. Neither clears the strongest-reference criterion.
### How do the noisy results compare with Netta's NPC?

These are end-to-end pilot comparisons. The two [NPC controls](https://arxiv.org/abs/2504.04506) keep their own original classifiers and selection rules. Both run on the same annotation vector as the candidate. Only the comparisons with the direct parent isolate the target weight. The wide panel additionally includes TypiClust and alternative ProbCover radii.

| Noise | Data and encoder | Weighted selector | vs NPC | vs weighted NPC | vs wider panel |
| --- | --- | --- | --- | --- | --- |
| Symmetric | CIFAR-100 BYOL | ProbCover | 25/56 (-0.30) | 26/56 (-0.19) | 12/56 (-1.34) |
| Symmetric | CIFAR-100 BYOL | MaxHerding | 5/56 (-1.99) | 6/56 (-1.88) | 0/56 (-3.03) |
| Symmetric | CIFAR-100 SimCLR | ProbCover | 24/56 (-0.35) | 17/56 (-0.60) | 8/56 (-1.30) |
| Symmetric | CIFAR-100 SimCLR | MaxHerding | 15/56 (-1.39) | 11/56 (-1.65) | 4/56 (-2.34) |
| Symmetric | ImageNet50 BYOL | ProbCover | 55/56 (+28.23) | 56/56 (+17.32) | 1/56 (-2.25) |
| Symmetric | ImageNet50 BYOL | MaxHerding | 55/56 (+29.46) | 56/56 (+18.56) | 19/56 (-1.02) |
| Asymmetric | CIFAR-100 BYOL | ProbCover | 53/56 (+2.01) | 46/56 (+1.79) | 29/56 (+0.30) |
| Asymmetric | CIFAR-100 BYOL | MaxHerding | 39/56 (+0.88) | 34/56 (+0.66) | 21/56 (-0.83) |
| Asymmetric | CIFAR-100 SimCLR | ProbCover | 51/56 (+1.46) | 55/56 (+2.03) | 33/56 (-0.06) |
| Asymmetric | CIFAR-100 SimCLR | MaxHerding | 39/56 (+0.65) | 48/56 (+1.23) | 11/56 (-0.86) |
| Asymmetric | ImageNet50 BYOL | ProbCover | 56/56 (+38.75) | 56/56 (+23.32) | 6/56 (-2.38) |
| Asymmetric | ImageNet50 BYOL | MaxHerding | 56/56 (+38.47) | 56/56 (+23.03) | 6/56 (-2.67) |

## CIFAR-100N

The fixed official human fine labels were checked against all 50,000 clean training labels before taking the eligible subset. All evaluations use the original clean test labels. Seeds 1–3 are averaged.

| Data and encoder | Parent | MLP vs parent | MLP vs best of four | 1NN vs parent |
| --- | --- | --- | --- | --- |
| CIFAR-100 BYOL | ProbCover | 12/14 (+1.62) | 12/14 (+1.00) | 3/14 (-0.30) |
| CIFAR-100 BYOL | MaxHerding | 10/14 (+0.49) | 4/14 (-1.29) | 13/14 (+0.77) |
| CIFAR-100 SimCLR | ProbCover | 13/14 (+1.05) | 3/14 (-0.20) | 6/14 (+0.19) |
| CIFAR-100 SimCLR | MaxHerding | 12/14 (+1.26) | 12/14 (+0.67) | 13/14 (+1.08) |

## Which other ideas survived on ImageNet50?

The later screen covered 107 method, bank and label combinations at four budgets. Of those, 37 were completed through all 14 budgets. The table shows selected clean ImageNet50 comparisons with complete pilot curves. A dash means that this variant did not have two complete repeats. The [full list](VOTE_RESULTS.md) includes the negative screens.

| Weight | Parent | Pilot vs parent | Pilot vs best four | Seeds 1–2 vs parent | Seeds 1–2 vs best four |
| --- | --- | --- | --- | --- | --- |
| Leader versus rest | U-Herding released | 9/14 (+0.42) | 9/14 (+0.41) | 4/14 (-0.26) | 1/14 (-0.62) |
| Adjusted Gini | U-Herding released | 10/14 (+0.27) | 10/14 (+0.26) | 6/14 (-0.06) | 2/14 (-0.43) |
| Adjusted margin | U-Herding released | 9/14 (+0.03) | 9/14 (+0.02) | 8/14 (+0.21) | 8/14 (-0.15) |
| Adjusted margin | MaxHerding | 13/14 (+1.75) | 9/14 (+0.03) | 12/14 (+1.28) | 3/14 (-0.27) |
| Shared adjusted margin | ProbCover | 13/14 (+1.06) | 2/14 (-0.43) | 12/14 (+0.92) | 2/14 (-0.48) |
| Prototype regret | ProbCover | 13/14 (+1.32) | 6/14 (-0.17) | 12/14 (+1.05) | 3/14 (-0.35) |
| Prototype regret | MaxHerding | 13/14 (+1.30) | 4/14 (-0.42) | 12/14 (+1.60) | 8/14 (+0.04) |
| Separate classifier draws | MaxHerding | 11/14 (+1.49) | 6/14 (-0.23) | — | — |
| Pooled leader probability | MaxHerding | 13/14 (+1.63) | 7/14 (-0.09) | — | — |
| Conditional regret | MaxHerding | 12/14 (+1.40) | 7/14 (-0.32) | — | — |
| Pair disagreement | MaxHerding | 13/14 (+1.44) | 5/14 (-0.28) | — | — |
| Margin and miss probability | MaxHerding | 13/14 (+1.30) | 3/14 (-0.42) | — | — |
| Brier regret | MaxHerding | 12/14 (+1.43) | 8/14 (-0.29) | — | — |
| Corrected Brier regret | ProbCover | 10/14 (+0.43) | 3/14 (-1.05) | — | — |

## Reference checks

* [Radius audit](RADIUS_RESULTS.md) tested 12 radii per bank from 0.45 to 1.00. Of 36 orders, 31 reached 1,400 labels. Plain ProbCover selected 0.65 on CIFAR-100 BYOL and SimCLR and 0.85 on ImageNet50 BYOL using mean clean pilot test MLP accuracy. The same radius applies to both arms at every budget and noise level. ImageNet50 at 0.90 was only 0.04 points behind. This tuning makes the comparison exploratory.
* On ImageNet50, giving plain ProbCover the better result of 0.85 and 0.90 at each budget and seed reduces the advantage of the fixed shared version at 0.85 to 10/14 (+0.43) over seeds 1–2. This is a sensitivity check. It lets the reference use test results to switch radius. On pilot CIFAR-100 BYOL, changing both arms from 0.65 to 0.60 changed the shared advantage from +0.68 to −0.10 points.
* [All complete curves and failed screens](VOTE_RESULTS.md) cover adjusted margin, Gini variants, leader versus rest, conditional and pair disagreement, ensemble scores and Brier regret. [Earlier transfer study](RESULTS.md) includes single-seed Barlow Twins and MoCo results with a fixed radius, outside this tuned-radius panel. [Earlier DAEM comparisons](../published_2026_controls_20261212/RESULTS.md) start with a random set of 500 labels and lack matched MLP scores on these three feature banks.
* [ProbCover](https://arxiv.org/abs/2205.11320), [MaxHerding](https://arxiv.org/abs/2407.12212) and [U-Herding](https://arxiv.org/abs/2412.20644) supply the acquisition references. Comparing a model to its neighbors has precedents such as [Contrastive Active Learning](https://aclanthology.org/2021.emnlp-main.51/). The hypothesis tested here is the specific local vote regret as a coverage weight, with or without the shared fraction. Novelty has not been established.

## Inspect the evidence

In [Acquisition results · 13.12](http://127.0.0.1:18510/acquisition-results), start with Summary. Choose Mean of seeds 1–2 to see the ablation and Pilot to see synthetic noise. Accuracy vs. MaxHerding sets MaxHerding at zero. Pseudocode gives all selection steps.

[Seed and budget differences](research_pairs.csv) · [Selection and 1NN audit](selection_audit.csv) · [Confidence intervals](validation_intervals.csv) · [All plotted observations](../../../vast_herding_dashboard_20261120/acquisition_review.csv) · [Reproduction steps](README.md#reproduce-the-analysis)
