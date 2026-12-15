# Which classifier wins as the budget grows?

Compared 460 classifiers on the same labeled images at 36 checkpoints. These are inference changes. The acquisition order never changes between classifiers.

The literature uses different definitions. [U-Herding, Fig. 4a](https://arxiv.org/pdf/2412.20644#page=9) groups supervised CIFAR-100 results by total labels. [BoSS, Appendix G](https://openreview.net/pdf?id=qTs6spvhOS#page=22) splits the curve by query cycle. [NPC, §4](https://arxiv.org/pdf/2504.04506#page=6) reports expected clean labels per class. The [IJCV benchmark](https://link.springer.com/article/10.1007/s11263-025-02372-z) includes up to 4,000 CIFAR-100 labels in its low-budget setting.

We use U-Herding’s low and mid endpoints of 2,000 and 6,000 for both datasets. Their CIFAR-100 high-budget plot goes up to 16,000. We stop at 10,000. The grid increases by 100 through 2,000 and by 500 thereafter. Every checkpoint appears once. The three ranges contain 20, eight and eight checkpoints.

## Reading the results

Each row selects the highest validation mean. Accuracy and gains use clean test targets. The observed peak describes the test ranking after the fact. Δ is in percentage points above the better original Local or Global at each bank, selector, rate and budget. A win beats both. The final column counts classifiers within 0.10 pp of the peak. All checkpoints are correlated.

Local settings are k / shrinkage λ / exponent α. Global shows λ / α. For covariance D and mean eigenvalue τ, the transform is $((1-λ)D+λτ I)^{-α}$. Normalize transformed features and compare with unit class means.

Within class replaces the covariance inputs with the differences between each labeled image and its observed class mean, using only the labeled set. It keeps the original quarter power and full training-pool mean.

Blend β combines cosine scores from Local 13 / 0.75 / 1.25 and Global 0 / 0.4. For B labels and C classes, use $r=B/(B+βC)$ and score $(1-r)s_L+r s_G$. A larger β keeps more Local weight. Half fixes r at 0.5.

## MaxHerding and ProbCover

| Labels | Budget | Validation pick | Accuracy | Δ | Wins | Test peak | Accuracy | Within 0.10 |
|---|---|---|---:|---:|---:|---|---:|---:|
| Clean | 100–2,000 | Blend 15 | 64.982% | +0.428 | 99/120 | Blend 15 | 64.982% | 4 |
| Clean | 2,500–6,000 | Within class | 69.703% | +1.151 | 48/48 | Within class | 69.703% | 1 |
| Clean | 6,500–10,000 | Blend 5 | 70.374% | +0.831 | 48/48 | Blend 5 | 70.374% | 6 |
| Symmetric 20–50% | 100–2,000 | Blend 120 | 59.696% | +0.634 | 384/480 | Blend 120 | 59.696% | 17 |
| Symmetric 20–50% | 2,500–6,000 | Half | 67.139% | +0.540 | 168/192 | Half | 67.139% | 3 |
| Symmetric 20–50% | 6,500–10,000 | Blend 30 | 68.576% | +0.519 | 178/192 | Blend 30 | 68.576% | 5 |
| CIFAR-100N | 100–2,000 | Blend 30 | 49.028% | +0.271 | 63/80 | Blend 30 | 49.028% | 7 |
| CIFAR-100N | 2,500–6,000 | Within class | 55.213% | +0.283 | 28/32 | Global 0.75 / 0.75 | 55.285% | 6 |
| CIFAR-100N | 6,500–10,000 | Global 0.75 / 1 | 56.606% | +0.666 | 32/32 | Global 0.75 / 1 | 56.606% | 3 |

- Clean gains +0.174 pp from separate choices versus Blend 15 throughout, averaging the three ranges equally.
- Symmetric 20–50% gains +0.073 pp from separate choices versus Blend 30 throughout, averaging the three ranges equally.
- CIFAR-100N gains +0.037 pp from separate choices versus Blend 15 throughout, averaging the three ranges equally.

## Including Random

| Labels | Budget | Validation pick | Accuracy | Δ | Wins | Test peak | Accuracy | Within 0.10 |
|---|---|---|---:|---:|---:|---|---:|---:|
| Clean | 100–2,000 | Blend 30 | 63.568% | +0.484 | 148/180 | Blend 60 | 63.571% | 7 |
| Clean | 2,500–6,000 | Within class | 69.419% | +1.184 | 72/72 | Within class | 69.419% | 1 |
| Clean | 6,500–10,000 | Blend 5 | 70.116% | +0.851 | 72/72 | Within class | 70.128% | 5 |
| Symmetric 20–50% | 100–2,000 | Local 100 / 0.5 / 0.75 | 58.000% | +0.666 | 557/720 | Local 50 / 0.5 / 1 | 58.040% | 19 |
| Symmetric 20–50% | 2,500–6,000 | Half | 66.849% | +0.532 | 264/288 | Half | 66.849% | 3 |
| Symmetric 20–50% | 6,500–10,000 | Blend 30 | 68.483% | +0.531 | 274/288 | Blend 30 | 68.483% | 5 |
| CIFAR-100N | 100–2,000 | Blend 30 | 47.254% | +0.313 | 103/120 | Blend 30 | 47.254% | 17 |
| CIFAR-100N | 2,500–6,000 | Within class | 54.895% | +0.317 | 44/48 | Global 0.75 / 0.75 | 54.940% | 7 |
| CIFAR-100N | 6,500–10,000 | Global 0.75 / 1 | 56.536% | +0.622 | 48/48 | Global 0.75 / 1 | 56.536% | 2 |

- Clean gains +0.229 pp from separate choices versus Blend 15 throughout, averaging the three ranges equally.
- Symmetric 20–50% gains +0.047 pp from separate choices versus Blend 60 throughout, averaging the three ranges equally.
- CIFAR-100N gains +0.068 pp from separate choices versus Blend 15 throughout, averaging the three ranges equally.

## Earlier cutoffs including Random

| Labels | Budget | Validation pick | Accuracy | Δ | Wins | Test peak | Accuracy | Within 0.10 |
|---|---|---|---:|---:|---:|---|---:|---:|
| Clean | 100–1,400 | Blend 60 | 62.201% | +0.566 | 100/126 | Blend 120 | 62.206% | 22 |
| Clean | 1,500–3,000 | Half | 67.181% | +0.454 | 62/72 | Half | 67.181% | 3 |
| Clean | 3,500–10,000 | Within class | 69.907% | +0.982 | 126/126 | Within class | 69.907% | 1 |
| Symmetric 20–50% | 100–1,400 | Local 100 / 0.5 / 0.75 | 55.644% | +0.888 | 423/504 | Local 100 / 0.5 / 1 | 55.687% | 5 |
| Symmetric 20–50% | 1,500–3,000 | Half | 64.264% | +0.472 | 260/288 | Blend 60 | 64.306% | 7 |
| Symmetric 20–50% | 3,500–10,000 | Within class | 67.876% | +0.454 | 464/504 | Blend 30 | 67.913% | 4 |
| CIFAR-100N | 100–1,400 | Local 100 / 0.75 / 1 | 45.221% | +0.307 | 64/84 | Local 13 / 0.5 / 0.75 unnormalized | 45.331% | 23 |
| CIFAR-100N | 1,500–3,000 | Within class | 52.049% | -0.066 | 27/48 | Blend 30 | 52.370% | 4 |
| CIFAR-100N | 3,500–10,000 | Global 0.3 / 0.5 | 55.939% | +0.436 | 78/84 | Global 0.75 / 1 | 56.027% | 5 |

- Clean gains +0.146 pp from separate choices versus Blend 15 throughout, averaging the three ranges equally.
- Symmetric 20–50% gains +0.054 pp from separate choices versus Blend 60 throughout, averaging the three ranges equally.
- CIFAR-100N gains -0.116 pp from separate choices versus Blend 30 throughout, averaging the three ranges equally.

## Where the active-learning result holds

Fix each validation choice from the first table and split its test gain by feature bank and acquisition method. The final column uses the same choice on both repeat draws. All entries are percentage points above the better original at each matched point.

| Labels | Range | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | MaxHerding | ProbCover | Repeats |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | low | +0.521 | +0.077 | +0.685 | +0.584 | +0.271 | +0.428 |
| Clean | mid | +0.934 | +0.587 | +1.933 | +1.186 | +1.117 | fixed |
| Clean | high | +0.706 | +1.036 | +0.750 | +1.011 | +0.650 | +0.831 |
| Symmetric 20–50% | low | +0.554 | -0.018 | +1.365 | +0.775 | +0.493 | +0.552 |
| Symmetric 20–50% | mid | +0.575 | +0.049 | +0.996 | +0.624 | +0.456 | +0.487 |
| Symmetric 20–50% | high | +0.576 | +0.424 | +0.556 | +0.721 | +0.316 | +0.420 |
| CIFAR-100N | low | +0.384 | +0.158 | — | +0.449 | +0.092 | +0.271 |
| CIFAR-100N | mid | +0.264 | +0.303 | — | +0.242 | +0.325 | fixed |
| CIFAR-100N | high | +0.557 | +0.775 | — | +0.706 | +0.626 | +0.666 |

## One change to each of the ten original leaders

Use the previously locked refinement for each parent. Entries show the test gain in pp against that parent within each range, including Random.

| Starting Local | Refinement | Clean low | Mid | High | Symmetric low | Mid | High | Human low | Mid | High |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local 13 / 0.5 / 0.75 | Local 5 / 0.5 / 0.75 | +0.048 | +0.141 | +0.176 | -0.013 | +0.108 | +0.130 | +0.022 | +0.149 | +0.155 |
| Local 13 / 0.75 / 1 | Local 13 / 0.75 / 1.25 | +0.127 | +0.105 | +0.093 | +0.140 | +0.117 | +0.095 | +0.083 | -0.003 | +0.036 |
| Local 13 / 0.5 / 1 | Local 13 / 0.6 / 1 | +0.054 | +0.052 | +0.095 | +0.069 | +0.054 | +0.068 | +0.069 | +0.151 | +0.171 |
| Local 100 / 0 / 0.4 | Local 5 / 0 / 0.4 | +0.088 | +0.502 | +0.589 | -0.149 | +0.409 | +0.457 | -0.058 | +0.366 | +0.439 |
| Local 13 / 0.3 / 0.5 | Local 13 / 0.3 / 0.65 | +0.099 | +0.052 | +0.034 | +0.122 | +0.101 | +0.070 | +0.032 | -0.052 | -0.091 |
| Local 13 / 0.2 / 0.5 | Local 5 / 0.2 / 0.5 | +0.023 | +0.137 | +0.182 | -0.018 | +0.105 | +0.122 | +0.006 | +0.140 | +0.149 |
| Local 50 / 0 / 0.4 | Local 5 / 0 / 0.4 | +0.008 | +0.330 | +0.377 | -0.144 | +0.234 | +0.272 | -0.075 | +0.258 | +0.266 |
| Local 13 / 0.3 / 0.75 | Local 13 / 0.5 / 0.75 | +0.077 | +0.101 | +0.114 | +0.084 | +0.072 | +0.093 | +0.100 | +0.225 | +0.263 |
| Local 100 / 0 / 0.5 | Local 5 / 0 / 0.5 | +0.167 | +0.692 | +0.781 | -0.152 | +0.571 | +0.630 | -0.023 | +0.487 | +0.537 |
| Local 50 / 0 / 0.5 | Local 50 / 0.3 / 0.5 | +0.114 | +0.247 | +0.310 | +0.047 | +0.196 | +0.236 | +0.113 | +0.291 | +0.353 |

## Verification

The [independent double-precision check](replay_within.csv) reproduced 79 of 80 middle-budget correct counts exactly. For clean CIFAR-100 BYOL with MaxHerding at 3,500 it gave 6,494 instead of 6,495 correct out of 10,000. The rounded mean gain and every paired win are unchanged. Clean and human active-learning conditions have fixed labels and selections. Reusing those conditions does not supply independent evidence.

## Robustness

CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL receive equal weight. The human condition only covers the two CIFAR banks. Symmetric noise averages 20, 30, 40 and 50%. Random averages ten shuffles per draw. The two additional draws change random orders and synthetic corruptions. They reuse the clean and human labels. The original ProbCover radii were selected with test feedback. ImageNet50 used a deterministic tie rule after full coverage at 9,047 labels.

We also selected the settings on one dataset and tested on the other. Separate choices per band did not reliably transfer. The validation sweeps are exploratory, and an independently confirmed state-of-the-art claim would require new data.

[Active learning only](active_only.csv) · [All rates and ranges](budget_winners.csv) · [Feature banks and selectors](budget_transfer.csv) · [Two extra draws](budget_repeats.csv) · [Fixed settings](against_fixed.csv) · [20 and 60 labels per class](per_class.csv) · [Selection on the other dataset](budget_holdout.csv)
