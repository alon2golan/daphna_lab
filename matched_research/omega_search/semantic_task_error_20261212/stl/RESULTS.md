# Native angular-weight results

Wins / paired budget cells, mean accuracy difference in percentage points. The strongest reference is the best of MaxHerding, classifier U-Herding and ProbCover separately in each cell. A four-budget screen includes the shared 100-label first round.

| Regime | Arm | vs direct parent | vs strongest of three | graph vs raw angle |
|---|---|---:|---:|---:|
| clean | graph_probcover | 2/4, -0.09 | 0/4, -1.08 | 2/4, +0.17 |
| clean | raw_probcover | 0/4, -0.26 | 0/4, -1.25 | — |
| clean | graph_maxherding | 3/4, +0.40 | 1/4, -0.41 | 3/4, +0.18 |
| clean | raw_maxherding | 2/4, +0.22 | 0/4, -0.59 | — |
| sym | graph_probcover | 12/32, -0.11 | 2/32, -3.42 | 5/32, -0.54 |
| sym | raw_probcover | 16/32, +0.44 | 4/32, -2.88 | — |
| sym | graph_maxherding | 15/32, +0.36 | 5/32, -1.90 | 18/32, +0.49 |
| sym | raw_maxherding | 11/32, -0.13 | 1/32, -2.39 | — |

The primary rule requires at least three strict wins in four native budgets and a mean gain of at least +0.5 points versus the pointwise strongest reference.

No arm passed the native screening rule in any condition.

## First-round anchor error

With the first 100 selections fixed to each parent, predict whether the target and its nearest selected raw image have different true classes. AUC is the probability that a random mismatch scores above a random match, with half credit for ties. True training labels are used only for this retrospective diagnostic.

| Arm | AUC, all targets | AUC, closest raw-distance quartile | Wrong anchors in closest quartile | Actual mismatch, bottom score decile | Actual mismatch, top decile |
|---|---:|---:|---:|---:|---:|
| graph_probcover | 0.853 | 0.825 | 23/1,225 | 0.6% | 67.1% |
| raw_probcover | 0.827 | 0.688 | 23/1,225 | 0.6% | 62.9% |
| graph_maxherding | 0.842 | 0.875 | 33/1,225 | 0.4% | 68.6% |
| raw_maxherding | 0.787 | 0.654 | 33/1,225 | 1.0% | 57.6% |

A post-hoc coverage check found that 32 of 1,070 wrong nearest-anchor labels were already within the original ProbCover radius after 100 selections. Such targets have zero incremental ProbCover gain for every candidate, regardless of their angular weight.

[Paired data by budget](paired.csv) · [Means by condition and draw](summary.csv) · [Acquisition receipts](geometry.json) · [Error deciles](calibration.csv)
