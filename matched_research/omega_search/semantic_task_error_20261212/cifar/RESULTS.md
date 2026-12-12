# Native angular-weight results

Wins / paired budget cells, mean accuracy difference in percentage points. The strongest reference is the best of MaxHerding, classifier U-Herding and ProbCover separately in each cell. A four-budget screen includes the shared 100-label first round.

| Regime | Arm | vs direct parent | vs strongest of three | graph vs raw angle |
|---|---|---:|---:|---:|
| clean | graph_probcover | 1/4, +0.10 | 1/4, +0.10 | 2/4, +0.17 |
| clean | raw_probcover | 1/4, -0.07 | 1/4, -0.07 | — |
| clean | graph_maxherding | 0/4, -0.49 | 0/4, -1.26 | 1/4, -0.20 |
| clean | raw_maxherding | 0/4, -0.29 | 0/4, -1.06 | — |
| sym | graph_probcover | 0/16, -0.86 | 0/16, -0.89 | 5/16, -0.23 |
| sym | raw_probcover | 0/16, -0.63 | 0/16, -0.66 | — |
| sym | graph_maxherding | 3/16, -0.61 | 0/16, -2.00 | 2/16, -0.53 |
| sym | raw_maxherding | 6/16, -0.08 | 2/16, -1.47 | — |
| asym | graph_probcover | 0/16, -1.01 | 0/16, -1.01 | 0/16, -0.89 |
| asym | raw_probcover | 4/16, -0.12 | 4/16, -0.12 | — |
| asym | graph_maxherding | 8/16, +0.18 | 0/16, -2.14 | 12/16, +0.31 |
| asym | raw_maxherding | 4/16, -0.13 | 0/16, -2.46 | — |
| human | graph_probcover | 3/4, +0.59 | 1/4, -0.40 | 2/4, +0.21 |
| human | raw_probcover | 3/4, +0.38 | 0/4, -0.62 | — |
| human | graph_maxherding | 0/4, -0.86 | 0/4, -1.90 | 0/4, -0.61 |
| human | raw_maxherding | 2/4, -0.25 | 0/4, -1.29 | — |

The primary rule requires at least three strict wins in four native budgets and a mean gain of at least +0.5 points versus the pointwise strongest reference.

No arm passed the native screening rule in any condition.

## First-round anchor error

With the first 100 selections fixed to each parent, predict whether the target and its nearest selected raw image have different true classes. AUC is the probability that a random mismatch scores above a random match, with half credit for ties. True training labels are used only for this retrospective diagnostic.

| Arm | AUC, all targets | AUC, closest raw-distance quartile | Wrong anchors in closest quartile | Actual mismatch, bottom score decile | Actual mismatch, top decile |
|---|---:|---:|---:|---:|---:|
| graph_probcover | 0.849 | 0.686 | 2,760/11,225 | 11.8% | 96.8% |
| raw_probcover | 0.840 | 0.630 | 2,760/11,225 | 16.2% | 96.6% |
| graph_maxherding | 0.752 | 0.664 | 3,871/11,225 | 19.5% | 89.6% |
| raw_maxherding | 0.765 | 0.643 | 3,871/11,225 | 23.1% | 91.2% |

A post-hoc coverage check found that 1,232 of 28,918 wrong nearest-anchor labels were already within the original ProbCover radius after 100 selections. Such targets have zero incremental ProbCover gain for every candidate, regardless of their angular weight.

[Paired data by budget](paired.csv) · [Means by condition and draw](summary.csv) · [Acquisition receipts](geometry.json) · [Error deciles](calibration.csv)
