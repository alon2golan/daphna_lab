# Learning the Gaussian and ball mixture on CIFAR-100 SimCLR

Both candidate arms began with the same first 100 ordinary MaxHerding images. The learned arm fitted nonnegative Gaussian and fixed-radius slopes to same-label agreement among all distinct labeled pairs, then used their relative size in greedy coverage. The other arm fixed the two slopes equal. Each completed its own 1,400-label trajectory. The fixed geometry-only arm shared its acquisition order across noise conditions. All observed labels trained the original 300-epoch classifier. The guards reproduced all 1,400 original MaxHerding picks, all 1,400 original ProbCover picks and the clean native first-100 accuracy.

Each cell gives strict wins / checkpoints and the paired mean difference in test accuracy, in percentage points. Best reference is the highest of MaxHerding, classifier U-Herding and fixed-radius ProbCover at each budget and noise setting. The native classifier was evaluated at 100, 400, 800 and 1,400 labels and raw cosine 1NN every 100 through 1,400.

| Setting | Learned vs Max, native | Learned vs best reference, native | Learned vs fixed half, native | Fixed half vs best reference, native | Learned vs best reference, 1NN |
|---|---:|---:|---:|---:|---:|
| Clean | 2/4, +0.09 | 1/4, -0.68 | 1/4, -0.30 | 3/4, -0.38 | 5/14, -0.27 |
| Symmetric 20–50% | 12/16, +1.04 | 9/16, -0.34 | 9/16, +0.31 | 4/16, -0.65 | 44/56, +0.25 |
| Asymmetric 20–50% | 12/16, +1.01 | 1/16, -1.31 | 11/16, +0.44 | 0/16, -1.75 | 4/56, -0.62 |
| CIFAR-100N | 2/4, -0.07 | 1/4, -1.12 | 2/4, +0.19 | 1/4, -1.31 | 0/14, -0.67 |

Restricting the descriptive symmetric-noise comparison to the three budgets after the common MaxHerding start gives 9/12 strict native wins and +0.26 pp against the strongest reference. The promotion rule includes the 100-label budget.

On newly labeled images in each subsequent batch, the learned jump improved observed pair-agreement prediction over a Gaussian-only fit in 10/10 settings for pairs inside the radius. On clean data the in-radius Brier loss fell by 0.129. These scores evaluate label agreement conditional on the selected sample. Classification accuracy is evaluated above.

At 100 labels all fits saw 2 in-radius pairs among 4,950 pairs. At 1,300 labels there were 736–775 in-radius pairs among 844,350. The fitted ball weight was positive in 126 of 130 acquisition rounds. The ten conditions share the same feature bank, the synthetic rates use a nested common random draw and all evaluations share the same clean test set.

The prespecified gate for a second bank did not pass on clean labels or either synthetic family.

[Learning rule](PROTOCOL.md) · [Closest prior work](prior.md) · [Independent real-data checks](real_formula_checks.csv) · [All paired budget results](paired.csv) · [Gains by family and reference](regimes.csv) · [Gains after the common start](after_common_start.csv) · [Paired 1NN test-image intervals](nearest_intervals.csv) · [Next-batch agreement](pair_prediction.csv) · [Pair support and weights by batch](fit_history.csv) · [Order checks](order_hashes.csv) · [Continuation gate](gate.json)
