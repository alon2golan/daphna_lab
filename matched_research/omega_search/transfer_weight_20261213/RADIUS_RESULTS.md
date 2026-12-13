# Can a new weight beat tuned ProbCover?

Choose one radius per bank using only plain ProbCover. Use all 14 clean budgets, equally weighted from 100 through 1,400. Keep that radius at every budget and every noise level. Results chosen using test accuracy are exploratory. No variant chooses its own radius.

The grid contains 12 radii from 0.45 to 1.00 per bank. Five orders ran out of uncovered images too early. All 31 remaining orders have complete cosine 1NN measurements. The training-purity alternative uses the largest radius tested with at least 95% pure balls under pseudo-labels, following [ProbCover section 3.3](https://arxiv.org/pdf/2205.11320). The paper's ImageNet experiment used DINO. This study uses BYOL on ImageNet50.

## Plain clean accuracy by radius

Only complete curves enter the ranks. Until a bank is complete its MLP leader is provisional. The gap is the leading plain mean minus the next highest mean.

| Bank | MLP curves | Purity | 1NN choice | MLP leader | Mean MLP | Runner-up | Gap (pp) |
|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | 10/10 | 0.50 | 0.60 | 0.65 | 55.444% | 0.60 | 0.229 |
| ImageNet50 BYOL | 11/11 | 0.65 | 0.85 | 0.85 | 81.400% | 0.90 | 0.040 |
| CIFAR-100 SimCLR | 10/10 | 0.50 | 0.65 | 0.65 | 45.192% | 0.70 | 0.218 |

## One weight across all three setups

The only change is which uncovered targets count more from the second batch on. Each cell shows strict wins / budgets (mean clean MLP gain in percentage points). The shared first 100 labels always tie. The last column allows plain ProbCover to use its best tested radius separately at every budget, while each candidate keeps its single radius. Results use seed 0. [Check the repeats](#new-acquisition-and-classifier-seeds).

| Weight | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | All 42 | Ties | Losses | vs best per budget |
|---|---|---|---|---|---|---|---|
| Shared prototype regret | 13/14 (+0.68) | 13/14 (+0.94) | 11/14 (+0.76) | 37/42 (+0.79) | 4 | 1 | 35/42 (+0.48) |
| Prototype regret | 13/14 (+0.83) | 9/14 (+0.11) | 13/14 (+1.32) | 35/42 (+0.75) | 3 | 4 | 31/42 (+0.45) |
| Shared adjusted margin | 9/14 (+0.10) | 13/14 (+1.16) | 13/14 (+1.06) | 35/42 (+0.77) | 3 | 4 | 32/42 (+0.46) |
| Direct uncertainty + shared regret | 12/14 (+0.55) | 13/14 (+0.96) | 11/14 (+0.60) | 36/42 (+0.70) | 3 | 3 | 30/42 (+0.40) |
| Shared adjusted Gini | 12/14 (+0.31) | 12/14 (+1.19) | 12/14 (+0.96) | 36/42 (+0.82) | 3 | 3 | 34/42 (+0.51) |

## What happens at nearby radii?

Each row compares each weight to plain ProbCover on that row's graph. The radius marked in bold has the highest plain mean in its bank. Each result gives strict wins / 14 budgets and mean MLP gain in percentage points. A dash means there is no complete matched curve. [All matched budgets](radius_sensitivity.csv).

| Bank | Radius | Plain MLP | Shared prototype regret | Prototype regret | Shared adjusted margin | Direct uncertainty + shared regret | Shared adjusted Gini |
|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | 0.50 | 52.238% | 9/14 (+0.70) | — | — | — | — |
| CIFAR-100 BYOL | 0.60 | 55.215% | 3/14 (-0.10) | 4/14 (-0.16) | 4/14 (-0.10) | — | — |
| CIFAR-100 BYOL | **0.65** | 55.444% | 13/14 (+0.68) | 13/14 (+0.83) | 9/14 (+0.10) | 12/14 (+0.55) | 12/14 (+0.31) |
| CIFAR-100 BYOL | 0.70 | 54.579% | 11/14 (+0.59) | — | — | — | — |
| ImageNet50 BYOL | 0.65 | 72.134% | 13/14 (+5.52) | 13/14 (+5.62) | 13/14 (+6.34) | 13/14 (+6.12) | 13/14 (+6.09) |
| ImageNet50 BYOL | 0.80 | 80.151% | 12/14 (+1.49) | — | — | — | — |
| ImageNet50 BYOL | **0.85** | 81.400% | 11/14 (+0.76) | 13/14 (+1.32) | 13/14 (+1.06) | 11/14 (+0.60) | 12/14 (+0.96) |
| ImageNet50 BYOL | 0.90 | 81.360% | 10/14 (+0.23) | 10/14 (+0.35) | 1/14 (-0.64) | 10/14 (+0.41) | 3/14 (-0.65) |
| CIFAR-100 SimCLR | 0.50 | 41.118% | 13/14 (+2.15) | — | — | — | — |
| CIFAR-100 SimCLR | 0.60 | 44.634% | 13/14 (+0.90) | — | — | — | — |
| CIFAR-100 SimCLR | **0.65** | 45.192% | 13/14 (+0.94) | 9/14 (+0.11) | 13/14 (+1.16) | 13/14 (+0.96) | 12/14 (+1.19) |
| CIFAR-100 SimCLR | 0.70 | 44.974% | 11/14 (+0.55) | — | — | — | — |

## Same-radius weight changes

Each entry gives strict wins / budgets and mean gain in percentage points. The initial 100 images are identical. Ties count in the denominator. Only full curves are shown. The last two columns add tuned ProbCover to the corresponding fixed reference panels. The strongest radius at each budget is a separate, deliberately demanding diagnostic that chooses after seeing every score.

| Bank | Radius | Weight | vs matched plain | vs best radius per budget | vs 3 + tuned | vs 8 + tuned |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | 0.65 | Adjusted margin | 4/14 (-0.14) | 2/14 (-0.49) | 4/14 (-0.14) | 4/14 (-0.14) |
| CIFAR-100 BYOL | 0.65 | Shared prototype regret | 13/14 (+0.68) | 13/14 (+0.32) | 13/14 (+0.68) | 13/14 (+0.68) |
| CIFAR-100 BYOL | 0.65 | Direct uncertainty + shared regret | 12/14 (+0.55) | 8/14 (+0.19) | 12/14 (+0.55) | 12/14 (+0.55) |
| CIFAR-100 BYOL | 0.65 | Adjusted Gini | 6/14 (-0.04) | 4/14 (-0.40) | 6/14 (-0.04) | 6/14 (-0.04) |
| CIFAR-100 BYOL | 0.65 | Shared adjusted margin | 9/14 (+0.10) | 6/14 (-0.26) | 9/14 (+0.10) | 9/14 (+0.10) |
| CIFAR-100 BYOL | 0.65 | Classifier margin | 10/14 (+0.41) | 8/14 (+0.05) | 10/14 (+0.41) | 10/14 (+0.41) |
| CIFAR-100 BYOL | 0.65 | Shared margin | 11/14 (+0.47) | 9/14 (+0.11) | 11/14 (+0.47) | 11/14 (+0.47) |
| CIFAR-100 BYOL | 0.65 | Prototype regret | 13/14 (+0.83) | 11/14 (+0.47) | 13/14 (+0.83) | 13/14 (+0.83) |
| CIFAR-100 BYOL | 0.65 | Shared adjusted Gini | 12/14 (+0.31) | 11/14 (-0.05) | 12/14 (+0.31) | 12/14 (+0.31) |
| CIFAR-100 BYOL | 0.65 | Total disagreement | 10/14 (+0.24) | 8/14 (-0.12) | 10/14 (+0.24) | 10/14 (+0.24) |
| ImageNet50 BYOL | 0.85 | Adjusted margin | 13/14 (+1.07) | 11/14 (+0.66) | 7/14 (+0.18) | 3/14 (-0.41) |
| ImageNet50 BYOL | 0.85 | Multiclass excess Gini | 10/14 (+0.72) | 9/14 (+0.31) | 4/14 (-0.17) | 1/14 (-0.76) |
| ImageNet50 BYOL | 0.85 | Conditional regret | 12/14 (+0.74) | 10/14 (+0.33) | 5/14 (-0.16) | 2/14 (-0.75) |
| ImageNet50 BYOL | 0.85 | Shared prototype regret | 11/14 (+0.76) | 9/14 (+0.35) | 5/14 (-0.13) | 3/14 (-0.72) |
| ImageNet50 BYOL | 0.85 | Direct uncertainty + shared regret | 11/14 (+0.60) | 9/14 (+0.19) | 5/14 (-0.29) | 1/14 (-0.88) |
| ImageNet50 BYOL | 0.85 | Distinct-neighbor Brier regret | 10/14 (+0.43) | 8/14 (+0.02) | 5/14 (-0.46) | 3/14 (-1.05) |
| ImageNet50 BYOL | 0.85 | Adjusted Gini | 10/14 (+0.83) | 9/14 (+0.42) | 5/14 (-0.06) | 2/14 (-0.65) |
| ImageNet50 BYOL | 0.85 | Shared adjusted margin | 13/14 (+1.06) | 13/14 (+0.65) | 5/14 (+0.16) | 2/14 (-0.43) |
| ImageNet50 BYOL | 0.85 | Pooled margin | 11/14 (+0.78) | 10/14 (+0.37) | 3/14 (-0.12) | 0/14 (-0.71) |
| ImageNet50 BYOL | 0.85 | Pooled leader probability | 12/14 (+0.83) | 11/14 (+0.41) | 6/14 (-0.07) | 2/14 (-0.66) |
| ImageNet50 BYOL | 0.85 | Adjusted margin × miss probability | 10/14 (+0.55) | 8/14 (+0.13) | 1/14 (-0.35) | 0/14 (-0.94) |
| ImageNet50 BYOL | 0.85 | Pair disagreement | 11/14 (+0.94) | 10/14 (+0.53) | 8/14 (+0.05) | 4/14 (-0.54) |
| ImageNet50 BYOL | 0.85 | Unadjusted leader versus rest | 9/14 (+0.29) | 7/14 (-0.12) | 2/14 (-0.61) | 1/14 (-1.19) |
| ImageNet50 BYOL | 0.85 | Prototype regret | 13/14 (+1.32) | 11/14 (+0.91) | 10/14 (+0.42) | 6/14 (-0.17) |
| ImageNet50 BYOL | 0.85 | Leader versus rest | 12/14 (+0.77) | 10/14 (+0.36) | 5/14 (-0.12) | 1/14 (-0.71) |
| ImageNet50 BYOL | 0.85 | Shared adjusted Gini | 12/14 (+0.96) | 11/14 (+0.55) | 8/14 (+0.06) | 4/14 (-0.53) |
| ImageNet50 BYOL | 0.85 | Ordinary Gini | 10/14 (+0.93) | 10/14 (+0.52) | 7/14 (+0.04) | 1/14 (-0.55) |
| ImageNet50 BYOL | 0.85 | Total disagreement | 11/14 (+0.68) | 10/14 (+0.27) | 5/14 (-0.21) | 2/14 (-0.80) |
| CIFAR-100 SimCLR | 0.65 | Adjusted margin | 11/14 (+0.42) | 11/14 (+0.27) | 11/14 (+0.35) | 9/14 (+0.24) |
| CIFAR-100 SimCLR | 0.65 | Shared prototype regret | 13/14 (+0.94) | 13/14 (+0.78) | 13/14 (+0.86) | 11/14 (+0.75) |
| CIFAR-100 SimCLR | 0.65 | Direct uncertainty + shared regret | 13/14 (+0.96) | 13/14 (+0.81) | 13/14 (+0.89) | 12/14 (+0.78) |
| CIFAR-100 SimCLR | 0.65 | Adjusted Gini | 11/14 (+0.23) | 10/14 (+0.08) | 11/14 (+0.16) | 10/14 (+0.05) |
| CIFAR-100 SimCLR | 0.65 | Shared adjusted margin | 13/14 (+1.16) | 13/14 (+1.00) | 13/14 (+1.08) | 13/14 (+0.97) |
| CIFAR-100 SimCLR | 0.65 | Classifier margin | 11/14 (+0.29) | 10/14 (+0.14) | 10/14 (+0.22) | 10/14 (+0.11) |
| CIFAR-100 SimCLR | 0.65 | Shared margin | 13/14 (+1.02) | 13/14 (+0.86) | 13/14 (+0.94) | 13/14 (+0.83) |
| CIFAR-100 SimCLR | 0.65 | Prototype regret | 9/14 (+0.11) | 9/14 (-0.04) | 9/14 (+0.04) | 7/14 (-0.07) |
| CIFAR-100 SimCLR | 0.65 | Shared coverage | 12/14 (+0.79) | 12/14 (+0.63) | 12/14 (+0.71) | 11/14 (+0.60) |
| CIFAR-100 SimCLR | 0.65 | Shared adjusted Gini | 12/14 (+1.19) | 12/14 (+1.04) | 12/14 (+1.12) | 12/14 (+1.01) |
| CIFAR-100 SimCLR | 0.65 | Total disagreement | 9/14 (+0.31) | 8/14 (+0.16) | 9/14 (+0.24) | 8/14 (+0.13) |

## Does the answer depend on how the radius is selected?

Compare with the identical-radius control on both the original MLP and cosine 1NN. Each row changes only the acquisition weight. An incomplete row shows its actual denominator. The group using the MLP choice may change until all radii finish.

| Bank | Weight | Choice | Radius | MLP vs plain | 1NN vs plain |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | Shared prototype regret | 1NN | 0.60 | 3/14 (-0.10) | 0/14 (-0.79) |
| CIFAR-100 BYOL | Shared prototype regret | MLP | 0.65 | 13/14 (+0.68) | 4/14 (-0.34) |
| CIFAR-100 BYOL | Shared prototype regret | paper | 0.50 | 9/14 (+0.70) | 6/14 (-0.31) |
| CIFAR-100 BYOL | Direct uncertainty + shared regret | MLP | 0.65 | 12/14 (+0.55) | 4/14 (-0.60) |
| CIFAR-100 BYOL | Shared adjusted margin | 1NN | 0.60 | 4/14 (-0.10) | 3/14 (-0.82) |
| CIFAR-100 BYOL | Shared adjusted margin | MLP | 0.65 | 9/14 (+0.10) | 2/14 (-0.91) |
| CIFAR-100 BYOL | Prototype regret | 1NN | 0.60 | 4/14 (-0.16) | 0/14 (-0.61) |
| CIFAR-100 BYOL | Prototype regret | MLP | 0.65 | 13/14 (+0.83) | 4/14 (-0.17) |
| CIFAR-100 BYOL | Shared adjusted Gini | MLP | 0.65 | 12/14 (+0.31) | 2/14 (-0.89) |
| ImageNet50 BYOL | Shared prototype regret | 1NN | 0.85 | 11/14 (+0.76) | 2/14 (-0.61) |
| ImageNet50 BYOL | Shared prototype regret | MLP | 0.85 | 11/14 (+0.76) | 2/14 (-0.61) |
| ImageNet50 BYOL | Shared prototype regret | paper | 0.65 | 13/14 (+5.52) | 13/14 (+2.48) |
| ImageNet50 BYOL | Direct uncertainty + shared regret | 1NN | 0.85 | 11/14 (+0.60) | 3/14 (-0.54) |
| ImageNet50 BYOL | Direct uncertainty + shared regret | MLP | 0.85 | 11/14 (+0.60) | 3/14 (-0.54) |
| ImageNet50 BYOL | Direct uncertainty + shared regret | paper | 0.65 | 13/14 (+6.12) | 13/14 (+2.31) |
| ImageNet50 BYOL | Shared adjusted margin | 1NN | 0.85 | 13/14 (+1.06) | 3/14 (-0.87) |
| ImageNet50 BYOL | Shared adjusted margin | MLP | 0.85 | 13/14 (+1.06) | 3/14 (-0.87) |
| ImageNet50 BYOL | Shared adjusted margin | paper | 0.65 | 13/14 (+6.34) | 13/14 (+1.40) |
| ImageNet50 BYOL | Prototype regret | 1NN | 0.85 | 13/14 (+1.32) | 12/14 (+0.63) |
| ImageNet50 BYOL | Prototype regret | MLP | 0.85 | 13/14 (+1.32) | 12/14 (+0.63) |
| ImageNet50 BYOL | Prototype regret | paper | 0.65 | 13/14 (+5.62) | 10/14 (+1.43) |
| ImageNet50 BYOL | Shared adjusted Gini | 1NN | 0.85 | 12/14 (+0.96) | 3/14 (-1.08) |
| ImageNet50 BYOL | Shared adjusted Gini | MLP | 0.85 | 12/14 (+0.96) | 3/14 (-1.08) |
| ImageNet50 BYOL | Shared adjusted Gini | paper | 0.65 | 13/14 (+6.09) | 13/14 (+1.91) |
| CIFAR-100 SimCLR | Shared prototype regret | 1NN | 0.65 | 13/14 (+0.94) | 6/14 (-0.11) |
| CIFAR-100 SimCLR | Shared prototype regret | MLP | 0.65 | 13/14 (+0.94) | 6/14 (-0.11) |
| CIFAR-100 SimCLR | Shared prototype regret | paper | 0.50 | 13/14 (+2.15) | 13/14 (+1.03) |
| CIFAR-100 SimCLR | Direct uncertainty + shared regret | 1NN | 0.65 | 13/14 (+0.96) | 9/14 (+0.28) |
| CIFAR-100 SimCLR | Direct uncertainty + shared regret | MLP | 0.65 | 13/14 (+0.96) | 9/14 (+0.28) |
| CIFAR-100 SimCLR | Shared adjusted margin | 1NN | 0.65 | 13/14 (+1.16) | 8/14 (+0.40) |
| CIFAR-100 SimCLR | Shared adjusted margin | MLP | 0.65 | 13/14 (+1.16) | 8/14 (+0.40) |
| CIFAR-100 SimCLR | Prototype regret | 1NN | 0.65 | 9/14 (+0.11) | 0/14 (-0.36) |
| CIFAR-100 SimCLR | Prototype regret | MLP | 0.65 | 9/14 (+0.11) | 0/14 (-0.36) |
| CIFAR-100 SimCLR | Shared adjusted Gini | 1NN | 0.65 | 12/14 (+1.19) | 7/14 (+0.28) |
| CIFAR-100 SimCLR | Shared adjusted Gini | MLP | 0.65 | 12/14 (+1.19) | 7/14 (+0.28) |

## New acquisition and classifier seeds

Fixed radii throughout. Keep each original plain order, recompute all later selections for every weighted method, and retrain both MLPs with the same seed. Only full curves appear. Count each budget once after averaging its two paired gains. Exclude the seed that informed the radius search. Plain 0.90 vs 0.85 measures radius sensitivity separately. [Measured repeat pairs](radius_repeats.csv).

| Bank | Weight or check | Control radius | Seed 1 | Seed 2 | Mean across new seeds |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | 13/14 (+0.87) | 12/14 (+0.65) | 13/14 (+0.76) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | 12/14 (+0.73) | 12/14 (+0.97) | 12/14 (+0.85) |
| ImageNet50 BYOL | Shared adjusted margin | 0.85 | 11/14 (+0.82) | 12/14 (+1.03) | 12/14 (+0.92) |
| ImageNet50 BYOL | Plain 0.90 vs plain 0.85 | 0.85 | 3/14 (-0.04) | 6/14 (+0.20) | 4/14 (+0.08) |
| ImageNet50 BYOL | Prototype regret | 0.85 | 12/14 (+1.05) | 12/14 (+1.06) | 12/14 (+1.05) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | 12/14 (+0.86) | 13/14 (+0.84) | 13/14 (+0.85) |

## Do the new seeds beat stronger controls?

The first column compares each method to its matched plain graph. On ImageNet50 we also check plain 0.90 and whichever of 0.85 or 0.90 did better at each seed and budget. The last column uses the best of the matched plain graph, MaxHerding and full-pool U-Herding. Take the maximum before averaging gains over the two new seeds. Released U-Herding has only the original seed in this comparison.

| Bank | Weight | vs matched | vs 0.90 | vs stronger radius | vs strongest of 3 |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | Shared prototype regret | 13/14 (+0.76) | — | — | 13/14 (+0.76) |
| ImageNet50 BYOL | Shared prototype regret | 12/14 (+0.85) | 11/14 (+0.77) | 10/14 (+0.43) | 4/14 (-0.30) |
| ImageNet50 BYOL | Shared adjusted margin | 12/14 (+0.92) | 13/14 (+0.84) | 11/14 (+0.51) | 2/14 (-0.22) |
| ImageNet50 BYOL | Prototype regret | 12/14 (+1.05) | 11/14 (+0.97) | 10/14 (+0.64) | 7/14 (-0.09) |
| CIFAR-100 SimCLR | Shared prototype regret | 13/14 (+0.85) | — | — | 13/14 (+0.74) |

## Transfer to other label conditions

Use the clean MLP control radius throughout. Report only complete matched 14-budget MLP comparisons. A missing pair is absent evidence. Human labels are the same verified official CIFAR-100N vector for each arm. The original clean test set remains fixed.

| Bank | Weight | Radius | Labels | MLP vs plain |
|---|---|---|---|---|
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | asym20 | 6/14 (-0.05) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | asym30 | 8/14 (+0.35) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | asym40 | 10/14 (+0.59) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | asym50 | 13/14 (+1.68) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | cifar100n | 13/14 (+1.37) |
| CIFAR-100 BYOL | Direct uncertainty + shared regret | 0.65 | cifar100n | 11/14 (+1.15) |
| CIFAR-100 BYOL | Shared adjusted margin | 0.65 | cifar100n | 10/14 (+0.61) |
| CIFAR-100 BYOL | Prototype regret | 0.65 | cifar100n | 11/14 (+0.93) |
| CIFAR-100 BYOL | Shared adjusted Gini | 0.65 | cifar100n | 10/14 (+0.60) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | sym20 | 12/14 (+1.04) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | sym30 | 5/14 (-0.54) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | sym40 | 1/14 (-0.78) |
| CIFAR-100 BYOL | Shared prototype regret | 0.65 | sym50 | 9/14 (+0.57) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | asym20 | 11/14 (+1.60) |
| ImageNet50 BYOL | Prototype regret | 0.85 | asym20 | 10/14 (+0.63) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | asym30 | 12/14 (+2.28) |
| ImageNet50 BYOL | Prototype regret | 0.85 | asym30 | 5/14 (-0.56) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | asym40 | 5/14 (-0.31) |
| ImageNet50 BYOL | Prototype regret | 0.85 | asym40 | 2/14 (-2.55) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | asym50 | 3/14 (-0.53) |
| ImageNet50 BYOL | Prototype regret | 0.85 | asym50 | 8/14 (+0.94) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | sym20 | 1/14 (-0.83) |
| ImageNet50 BYOL | Prototype regret | 0.85 | sym20 | 10/14 (+1.02) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | sym30 | 1/14 (-1.41) |
| ImageNet50 BYOL | Prototype regret | 0.85 | sym30 | 10/14 (+0.87) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | sym40 | 5/14 (-0.12) |
| ImageNet50 BYOL | Prototype regret | 0.85 | sym40 | 10/14 (+1.33) |
| ImageNet50 BYOL | Shared prototype regret | 0.85 | sym50 | 1/14 (-1.47) |
| ImageNet50 BYOL | Prototype regret | 0.85 | sym50 | 3/14 (-0.71) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | asym20 | 13/14 (+1.00) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | asym30 | 7/14 (+0.03) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | asym40 | 11/14 (+0.61) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | asym50 | 9/14 (+0.34) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | cifar100n | 13/14 (+1.10) |
| CIFAR-100 SimCLR | Direct uncertainty + shared regret | 0.65 | cifar100n | 13/14 (+1.04) |
| CIFAR-100 SimCLR | Shared adjusted margin | 0.65 | cifar100n | 13/14 (+1.77) |
| CIFAR-100 SimCLR | Prototype regret | 0.65 | cifar100n | 8/14 (+0.46) |
| CIFAR-100 SimCLR | Shared adjusted Gini | 0.65 | cifar100n | 13/14 (+1.10) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | sym20 | 12/14 (+1.22) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | sym30 | 11/14 (+0.33) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | sym40 | 11/14 (+0.50) |
| CIFAR-100 SimCLR | Shared prototype regret | 0.65 | sym50 | 4/14 (-0.72) |

## Checks and limitations

The MLP is the original 300-epoch evaluator trained on every selected label. The radius search and main comparisons use seed 0. The repeat section uses seeds 1 and 2 on the same test images. We verify the split and annotation hashes. These nested budgets are correlated. The human split is separate from simulated corruption. Two older repeated fits on the same initial SimCLR labels at training-purity radius 0.50 and asymmetric 20% differed by one prediction. Both weights use the parent fit for that identical start. [Original measurements](radius_initial_refits.csv).

See [the complete grid](radius_grid.csv), [all radius scores](radius_scores.csv), [paired gains](radius_comparisons.csv), [summary by regime](radius_summary.csv) and [per-budget diagnostic](radius_diagnostics.csv). The comparison files distinguish the same radius, a different radius and other selectors. Only the same-radius rows support a claim about the effect of a weight.
