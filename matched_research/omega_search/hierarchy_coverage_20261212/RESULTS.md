# Hierarchical occupancy results

Giving more weight to unrepresented clusters improves the original ProbCover on clean CIFAR-100 SimCLR and ImageNet50 BYOL. One cut gives comparable CIFAR accuracy and a larger ImageNet gain. Across all 14 clean ImageNet budgets both variants still trail the strongest published acquisition baseline. The symmetric CIFAR gain over the strongest core control changes across annotation draws.

Entries give strict wins / paired budget cells and mean original-classifier accuracy difference in percentage points. The strongest core reference is chosen separately per condition and budget from MaxHerding, classifier U-Herding and ProbCover. Each included condition has a complete four-budget comparison. A dash denotes an unmeasured or inapplicable comparison.

| Bank | Arm | Clean vs parent | Clean vs strongest core | Clean, 14 budgets vs core | Symmetric 20–50% vs core | Asymmetric 20–50% vs core | Human vs core |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | multi_maxherding | 1/4, -0.42 | 0/4, -1.21 | 0/14, -1.26 | 0/16, -2.00 | 0/16, -1.81 | 0/4, -1.49 |
| CIFAR-100 SimCLR, sealed | single_maxherding | 1/4, -0.42 | 0/4, -1.21 | 0/14, -1.01 | 0/16, -2.57 | 2/16, -1.42 | 1/4, -1.38 |
| CIFAR-100 SimCLR, sealed | multi_probcover | 3/4, +0.41 | 3/4, +0.41 | 11/14, +0.38 | 10/16, +0.27 | 12/16, +0.64 | 2/4, -0.29 |
| CIFAR-100 SimCLR, sealed | single_probcover | 3/4, +0.43 | 3/4, +0.43 | 11/14, +0.33 | 10/16, +0.24 | 8/16, -0.03 | 2/4, -0.41 |
| ImageNet50 BYOL | multi_maxherding | 2/4, -0.21 | 0/4, -1.13 | 0/14, -1.11 | 5/16, -1.20 | 3/16, -1.51 | — |
| ImageNet50 BYOL | single_maxherding | 2/4, -0.02 | 0/4, -0.94 | 0/14, -0.87 | 5/16, -0.47 | 7/16, -0.47 | — |
| ImageNet50 BYOL | multi_probcover | 4/4, +1.75 | 0/4, -8.82 | 0/14, -7.53 | 0/16, -7.35 | 0/16, -6.95 | — |
| ImageNet50 BYOL | single_probcover | 4/4, +2.27 | 0/4, -8.30 | 0/14, -7.21 | 0/16, -7.59 | 0/16, -7.16 | — |
| CIFAR-100 SimCLR, local draw | multi_maxherding | 2/4, -0.38 | 0/4, -1.15 | — | 3/16, -1.38 | 2/16, -1.26 | 1/4, -1.29 |
| CIFAR-100 SimCLR, local draw | single_maxherding | 1/4, -0.23 | 0/4, -1.00 | — | 0/16, -1.96 | 2/16, -1.60 | 1/4, -1.06 |
| CIFAR-100 SimCLR, local draw | multi_probcover | 3/4, +0.63 | 3/4, +0.63 | — | 8/16, -0.17 | 5/16, -0.13 | 2/4, -0.41 |
| CIFAR-100 SimCLR, local draw | single_probcover | 3/4, +0.64 | 3/4, +0.64 | — | 8/16, +0.09 | 7/16, -0.10 | 1/4, -0.73 |

The sealed banks use their original feature bytes and annotation realizations. The local CIFAR bank uses a separate validated extraction and a fresh synthetic draw. Human labels are the fixed, aligned CIFAR-100N vector. Local native evaluation has four budgets.

## Comparisons passing the four-budget screen

- simclr, multi_probcover, asym30: 3/4, +0.68 pp.
- simclr, multi_probcover, asym40: 3/4, +1.40 pp.
- simclr, multi_probcover, sym20: 4/4, +0.91 pp.
- simclr, single_probcover, sym20: 4/4, +0.94 pp.
- simclr, single_probcover, sym40: 3/4, +0.71 pp.
- imagenet50, single_maxherding, asym50: 3/4, +0.64 pp.
- local_cifar, multi_probcover, clean: 3/4, +0.63 pp.
- local_cifar, single_probcover, clean: 3/4, +0.64 pp.
- local_cifar, single_probcover, sym20: 3/4, +0.54 pp.

## Strict direct-parent comparisons

Each arm uses its original unweighted MaxHerding or ProbCover as reference in this table.

| Bank | Arm | Clean, four budgets | Clean, 14 budgets | Symmetric 20–50% | Asymmetric 20–50% | Fixed CIFAR-100N |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | multi_maxherding | 1/4, -0.42 | 1/14, -0.53 | 4/16, -0.76 | 5/16, -0.40 | 1/4, -0.61 |
| CIFAR-100 SimCLR, sealed | single_maxherding | 1/4, -0.42 | 3/14, -0.27 | 0/16, -1.33 | 7/16, -0.01 | 1/4, -0.50 |
| CIFAR-100 SimCLR, sealed | multi_probcover | 3/4, +0.41 | 12/14, +0.46 | 11/16, +0.42 | 15/16, +0.91 | 3/4, +0.33 |
| CIFAR-100 SimCLR, sealed | single_probcover | 3/4, +0.43 | 12/14, +0.41 | 11/16, +0.38 | 11/16, +0.24 | 3/4, +0.20 |
| ImageNet50 BYOL | multi_maxherding | 2/4, -0.21 | 6/14, +0.01 | 8/16, -0.29 | 6/16, -0.82 | — |
| ImageNet50 BYOL | single_maxherding | 2/4, -0.02 | 10/14, +0.25 | 11/16, +0.43 | 10/16, +0.23 | — |
| ImageNet50 BYOL | multi_probcover | 4/4, +1.75 | 14/14, +2.61 | 10/16, +0.61 | 10/16, +1.01 | — |
| ImageNet50 BYOL | single_probcover | 4/4, +2.27 | 14/14, +2.94 | 9/16, +0.36 | 11/16, +0.79 | — |
| CIFAR-100 SimCLR, local draw | multi_maxherding | 2/4, -0.38 | — | 9/16, +0.00 | 15/16, +1.06 | 1/4, -0.25 |
| CIFAR-100 SimCLR, local draw | single_maxherding | 1/4, -0.23 | — | 2/16, -0.58 | 13/16, +0.73 | 2/4, -0.02 |
| CIFAR-100 SimCLR, local draw | multi_probcover | 3/4, +0.63 | — | 8/16, -0.14 | 5/16, -0.13 | 4/4, +0.58 |
| CIFAR-100 SimCLR, local draw | single_probcover | 3/4, +0.64 | — | 8/16, +0.12 | 7/16, -0.10 | 3/4, +0.26 |

## Does integrating across scales improve on one cut?

The six-reference comparison extends the core with released U-Herding, calibrated ProbCover and TypiClust on the original sealed feature banks.

| Bank | Multiscale arm | Clean vs single cut | Symmetric vs single cut | Clean vs six references | Clean, 14 budgets vs six references |
|---|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | multi_maxherding | 2/4, -0.00 | 10/16, +0.58 | 0/4, -1.32 | 0/14, -1.37 |
| CIFAR-100 SimCLR, sealed | multi_probcover | 1/4, -0.03 | 4/16, +0.03 | 2/4, +0.30 | 9/14, +0.27 |
| ImageNet50 BYOL | multi_maxherding | 2/4, -0.19 | 3/16, -0.73 | 0/4, -1.82 | 0/14, -1.71 |
| ImageNet50 BYOL | multi_probcover | 1/4, -0.52 | 10/16, +0.24 | 0/4, -9.51 | 0/14, -8.14 |
| CIFAR-100 SimCLR, local draw | multi_maxherding | 1/4, -0.15 | 9/16, +0.58 | — | — |
| CIFAR-100 SimCLR, local draw | multi_probcover | 2/4, -0.01 | 4/16, -0.25 | — | — |

## Matched clean-test intervals

Mean native accuracy change in percentage points across all 14 budgets, with 95% class-stratified bootstrap intervals. Each resampled clean test image contributes all its budget predictions together; the interval conditions on the selected trajectories.

| Bank | Arm | Reference | Mean [95% interval], pp |
|---|---|---|---:|
| CIFAR-100 SimCLR, sealed | multi_probcover | probcover | +0.46 [+0.20, +0.70] |
| CIFAR-100 SimCLR, sealed | single_probcover | probcover | +0.41 [+0.16, +0.65] |
| CIFAR-100 SimCLR, sealed | multi_probcover | single_probcover | +0.05 [-0.16, +0.26] |
| CIFAR-100 SimCLR, sealed | multi_maxherding | maxherding | -0.53 [-0.87, -0.18] |
| CIFAR-100 SimCLR, sealed | single_maxherding | maxherding | -0.27 [-0.60, +0.06] |
| CIFAR-100 SimCLR, sealed | multi_maxherding | single_maxherding | -0.25 [-0.54, +0.03] |
| ImageNet50 BYOL | multi_probcover | probcover | 7/14 paired prediction sets available |
| ImageNet50 BYOL | single_probcover | probcover | 7/14 paired prediction sets available |
| ImageNet50 BYOL | multi_probcover | single_probcover | -0.33 [-0.64, -0.01] |
| ImageNet50 BYOL | multi_maxherding | maxherding | 0/14 paired prediction sets available |
| ImageNet50 BYOL | single_maxherding | maxherding | 0/14 paired prediction sets available |
| ImageNet50 BYOL | multi_maxherding | single_maxherding | -0.24 [-0.58, +0.10] |

ImageNet50 archived ProbCover kept scalar accuracies. A fresh fit on each identical label set matched the archived scalar at 7/14 budgets, with a maximum absolute difference of 0.32 pp. Equal scalars also do not identify the original per-image predictions.
- multi_probcover against the fresh ProbCover refit, all 14 budgets: +2.63 pp [+2.28, +2.97].
- single_probcover against the fresh ProbCover refit, all 14 budgets: +2.95 pp [+2.55, +3.35].

## Raw cosine 1NN

Strict wins and mean percentage-point change versus the pointwise strongest core 1NN reference across all 14 budgets.

| Bank | Arm | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed CIFAR-100N |
|---|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | multi_maxherding | 0/14, -1.59 | 5/56, -1.43 | 1/56, -1.41 | 0/14, -0.91 |
| CIFAR-100 SimCLR, sealed | single_maxherding | 0/14, -1.38 | 0/56, -1.80 | 1/56, -1.41 | 1/14, -0.72 |
| CIFAR-100 SimCLR, sealed | multi_probcover | 10/14, +0.31 | 53/56, +0.53 | 50/56, +0.62 | 10/14, +0.31 |
| CIFAR-100 SimCLR, sealed | single_probcover | 12/14, +0.39 | 47/56, +0.34 | 28/56, +0.17 | 12/14, +0.23 |
| ImageNet50 BYOL | multi_maxherding | 2/14, -0.29 | 5/56, -1.72 | 5/56, -1.44 | — |
| ImageNet50 BYOL | single_maxherding | 9/14, -0.03 | 13/56, -0.68 | 17/56, -0.42 | — |
| ImageNet50 BYOL | multi_probcover | 0/14, -3.95 | 3/56, -4.21 | 3/56, -4.02 | — |
| ImageNet50 BYOL | single_probcover | 0/14, -3.88 | 3/56, -3.63 | 4/56, -3.39 | — |
| CIFAR-100 SimCLR, local draw | multi_maxherding | 0/14, -1.55 | 0/56, -1.01 | 11/56, -0.72 | 0/14, -1.00 |
| CIFAR-100 SimCLR, local draw | single_maxherding | 0/14, -1.38 | 3/56, -0.70 | 12/56, -0.66 | 1/14, -0.76 |
| CIFAR-100 SimCLR, local draw | multi_probcover | 10/14, +0.31 | 9/56, -0.57 | 14/56, -0.11 | 9/14, +0.27 |
| CIFAR-100 SimCLR, local draw | single_probcover | 12/14, +0.39 | 17/56, -0.13 | 31/56, +0.17 | 11/14, +0.19 |

For a fixed acquisition and uniform wrong-class flips at rate p, the nearest anchor gives the correct test label with probability 1−p if it was originally right and p/(C−1) if it was wrong. Consequently the expected 1NN gain versus a fixed parent is the clean gain multiplied by 1−pC/(C−1). At noise rates of 20–50% this multiplier is positive, so the expected sign matches the clean 1NN sign at every budget. This average over annotation draws applies to these fixed orders and raw 1NN. The refitted MLP and label-adaptive U-Herding use separate measured results. [Earlier exact-noise evaluation](../adaptive_coverage/noise_expectation/README.md)

| CIFAR multiscale ProbCover vs original ProbCover | Expected gain, pp | Original draw, pp | Independent draw, pp |
|---|---:|---:|---:|
| Symmetric 20% | +0.24 | +0.55 | -0.08 |
| Symmetric 30% | +0.21 | +0.73 | -0.46 |
| Symmetric 40% | +0.18 | +0.55 | -0.72 |
| Symmetric 50% | +0.15 | +0.65 | -0.50 |

## Multiscale versus median-cut occupancy

Scores are compared on the multiscale arm’s identical selected history at the start of each batch. Overlap counts compare completed orders at the endpoint. The target-weight difference is averaged over all eligible images. Rank correlation compares the candidate acquisition scores.

| Bank | Arm | Endpoint | Mean absolute weight difference | Different weights | Score rank correlation | Shared with parent | Shared with single scale |
|---|---|---:|---:|---:|---:|---:|---:|
| simclr | multi_maxherding | 100 | 0.000 | 0.0% | 1.000 | 71 | 100 |
| simclr | multi_maxherding | 400 | 0.085 | 33.7% | 0.986 | 248 | 319 |
| simclr | multi_maxherding | 800 | 0.057 | 28.1% | 0.983 | 511 | 609 |
| simclr | multi_maxherding | 1400 | 0.045 | 27.1% | 0.975 | 958 | 1047 |
| simclr | multi_probcover | 100 | 0.000 | 0.0% | 1.000 | 74 | 100 |
| simclr | multi_probcover | 400 | 0.096 | 39.0% | 0.970 | 285 | 349 |
| simclr | multi_probcover | 800 | 0.098 | 37.5% | 0.943 | 578 | 662 |
| simclr | multi_probcover | 1400 | 0.078 | 34.6% | 0.898 | 1041 | 1138 |
| imagenet50 | multi_maxherding | 100 | 0.000 | 0.0% | 1.000 | 67 | 88 |
| imagenet50 | multi_maxherding | 400 | 0.076 | 32.9% | 0.987 | 313 | 337 |
| imagenet50 | multi_maxherding | 800 | 0.045 | 26.0% | 0.982 | 633 | 655 |
| imagenet50 | multi_maxherding | 1400 | 0.029 | 23.8% | 0.978 | 1131 | 1151 |
| imagenet50 | multi_probcover | 100 | 0.000 | 0.0% | 1.000 | 89 | 91 |
| imagenet50 | multi_probcover | 400 | 0.134 | 49.9% | 0.916 | 346 | 359 |
| imagenet50 | multi_probcover | 800 | 0.130 | 45.3% | 0.859 | 677 | 690 |
| imagenet50 | multi_probcover | 1400 | 0.092 | 38.3% | 0.813 | 1061 | 1086 |
| local_cifar | multi_maxherding | 100 | 0.000 | 0.0% | 1.000 | 71 | 100 |
| local_cifar | multi_maxherding | 400 | 0.086 | 34.1% | 0.986 | 249 | 321 |
| local_cifar | multi_maxherding | 800 | 0.060 | 28.7% | 0.982 | 531 | 627 |
| local_cifar | multi_maxherding | 1400 | 0.044 | 27.0% | 0.977 | 975 | 1065 |
| local_cifar | multi_probcover | 100 | 0.000 | 0.0% | 1.000 | 74 | 100 |
| local_cifar | multi_probcover | 400 | 0.096 | 39.0% | 0.970 | 285 | 349 |
| local_cifar | multi_probcover | 800 | 0.098 | 37.5% | 0.943 | 578 | 662 |
| local_cifar | multi_probcover | 1400 | 0.078 | 34.6% | 0.898 | 1041 | 1138 |

[Frozen classification and acquisition protocol](PROTOCOL.md)

The two CIFAR clean readouts use the same training identities and clean test images. The overlap audit separately checks exact order positions and the selected sets. [CIFAR acquisition overlap](cifar_replay.csv)

## Unrepresented target mass after 1,400 labels

Each entry is the probability that a uniformly sampled eligible image belongs to an unrepresented cluster when the cut is drawn from the study’s log-scale prior.

| Bank | Parent | Parent order | Multiscale order | Median-cut order |
|---|---|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | maxherding | 8.13% | 3.80% | 6.06% |
| CIFAR-100 SimCLR, sealed | probcover | 13.99% | 7.93% | 8.70% |
| ImageNet50 BYOL | maxherding | 4.66% | 2.48% | 4.31% |
| ImageNet50 BYOL | probcover | 17.37% | 8.77% | 11.77% |
| CIFAR-100 SimCLR, local draw | maxherding | 8.13% | 3.51% | 6.06% |
| CIFAR-100 SimCLR, local draw | probcover | 13.99% | 7.93% | 8.70% |

## How often weighted ProbCover changes a raw decision

Before each of the 1,400 choices, recompute original unweighted ProbCover on that arm’s identical history. The first three counts sum to 1,400. A lower-degree selection covers fewer previously uncovered raw targets than the original argmax on that same step.

| Bank | Arm | Same image | Different best-degree tie | Lower raw degree | Mean raw targets forgone per selection |
|---|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR, sealed | multi_probcover | 357 | 507 | 536 | 2.18 |
| CIFAR-100 SimCLR, sealed | single_probcover | 885 | 12 | 503 | 2.26 |
| ImageNet50 BYOL | multi_probcover | 512 | 588 | 300 | 1.03 |
| ImageNet50 BYOL | single_probcover | 1,161 | 10 | 229 | 1.04 |

ImageNet50 BYOL had 1 of 1,399 bisections reach the prespecified 100-iteration limit.
