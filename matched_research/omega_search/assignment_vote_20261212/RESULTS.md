# One-more-vote assignment acquisition

Each image’s weight counts the classes that could become optimal matches for its fixed spherical cluster after one extra label of that class. Each weighted image sits in the original MaxHerding or ProbCover objective. An independent-row control removes the one-to-one class constraint and changes nothing else. [Protocol and formula](PROTOCOL.md)

Strict wins / available native checkpoints and mean accuracy gain, percentage points. Strongest eight is the per-cell maximum of raw MaxHerding, classifier U-Herding, raw ProbCover, released U-Herding, calibrated ProbCover, TypiClust, original NPC and weighted NPC. Fresh SimCLR has three distinct matched paper controls. Noise groups combine four rates at 100, 400, 800 and 1,400 labels. Clean sealed banks use all 14 budgets. All arms share the starting 100 labels with their own direct parent.

| Bank | Method | Regime | vs parent | vs independent rows | vs strongest panel |
|---|---|---|---:|---:|---:|
| fresh_simclr | assignment_max | clean | 0/4, -2.34 | 0/4, -1.03 | 0/4, -3.11 |
| fresh_simclr | assignment_max | symmetric | 1/16, -1.95 | 5/16, -0.41 | 0/16, -3.34 |
| fresh_simclr | assignment_max | asymmetric | 2/16, -0.74 | 5/16, -0.12 | 0/16, -3.06 |
| fresh_simclr | assignment_max | cifar100n | 0/4, -2.21 | 0/4, -0.56 | 0/4, -3.26 |
| fresh_simclr | row_max | clean | 0/4, -1.30 | — | 0/4, -2.08 |
| fresh_simclr | row_max | symmetric | 2/16, -1.54 | — | 0/16, -2.93 |
| fresh_simclr | row_max | asymmetric | 1/16, -0.61 | — | 0/16, -2.94 |
| fresh_simclr | row_max | cifar100n | 0/4, -1.66 | — | 0/4, -2.70 |
| fresh_simclr | assignment_pc | clean | 0/4, -1.04 | 1/4, -0.19 | 0/4, -1.04 |
| fresh_simclr | assignment_pc | symmetric | 0/16, -1.38 | 5/16, -0.05 | 0/16, -1.41 |
| fresh_simclr | assignment_pc | asymmetric | 0/16, -1.18 | 5/16, -0.16 | 0/16, -1.18 |
| fresh_simclr | assignment_pc | cifar100n | 2/4, +0.26 | 3/4, +1.06 | 1/4, -0.73 |
| fresh_simclr | row_pc | clean | 0/4, -0.85 | — | 0/4, -0.85 |
| fresh_simclr | row_pc | symmetric | 2/16, -1.33 | — | 2/16, -1.36 |
| fresh_simclr | row_pc | asymmetric | 1/16, -1.02 | — | 1/16, -1.02 |
| fresh_simclr | row_pc | cifar100n | 1/4, -0.80 | — | 0/4, -1.80 |
| simclr | assignment_max | clean | 0/14, -2.25 | 2/14, -0.88 | 0/14, -3.09 |
| simclr | assignment_max | symmetric | 0/16, -1.99 | 4/16, -0.58 | 0/16, -4.65 |
| simclr | assignment_max | asymmetric | 2/16, -0.84 | 5/16, -0.57 | 0/16, -2.92 |
| simclr | assignment_max | cifar100n | 0/4, -1.73 | 1/4, -0.56 | 0/4, -3.19 |
| simclr | row_max | clean | 2/14, -1.38 | — | 0/14, -2.22 |
| simclr | row_max | symmetric | 1/16, -1.40 | — | 0/16, -4.07 |
| simclr | row_max | asymmetric | 3/16, -0.27 | — | 1/16, -2.34 |
| simclr | row_max | cifar100n | 1/4, -1.18 | — | 0/4, -2.63 |
| simclr | assignment_pc | clean | 2/14, -1.71 | 4/14, -0.87 | 2/14, -1.89 |
| simclr | assignment_pc | symmetric | 3/16, -0.72 | 3/16, -0.20 | 2/16, -2.29 |
| simclr | assignment_pc | asymmetric | 2/16, -0.65 | 1/16, -0.67 | 1/16, -1.58 |
| simclr | assignment_pc | cifar100n | 1/4, -0.31 | 3/4, +0.40 | 0/4, -1.51 |
| simclr | row_pc | clean | 2/14, -0.83 | — | 2/14, -1.02 |
| simclr | row_pc | symmetric | 4/16, -0.52 | — | 2/16, -2.09 |
| simclr | row_pc | asymmetric | 8/16, +0.02 | — | 4/16, -0.91 |
| simclr | row_pc | cifar100n | 1/4, -0.71 | — | 0/4, -1.91 |
| byol | assignment_max | clean | 1/14, -1.55 | 5/14, -0.31 | 0/14, -4.26 |
| byol | assignment_max | symmetric | 3/16, -0.70 | 2/16, -0.82 | 0/16, -4.28 |
| byol | assignment_max | asymmetric | 3/16, -0.54 | 8/16, +0.36 | 0/16, -3.15 |
| byol | assignment_max | cifar100n | 0/4, -1.19 | 0/4, -1.22 | 0/4, -3.24 |
| byol | row_max | clean | 1/14, -1.24 | — | 0/14, -3.95 |
| byol | row_max | symmetric | 4/16, +0.12 | — | 0/16, -3.46 |
| byol | row_max | asymmetric | 2/16, -0.90 | — | 0/16, -3.51 |
| byol | row_max | cifar100n | 1/4, +0.04 | — | 0/4, -2.02 |
| byol | assignment_pc | clean | 0/14, -2.69 | 2/14, -0.85 | 0/14, -2.69 |
| byol | assignment_pc | symmetric | 2/16, -1.07 | 1/16, -1.39 | 0/16, -2.23 |
| byol | assignment_pc | asymmetric | 0/16, -1.16 | 4/16, -0.29 | 0/16, -1.63 |
| byol | assignment_pc | cifar100n | 0/4, -0.76 | 0/4, -1.08 | 0/4, -1.98 |
| byol | row_pc | clean | 0/14, -1.84 | — | 0/14, -1.84 |
| byol | row_pc | symmetric | 7/16, +0.32 | — | 5/16, -0.83 |
| byol | row_pc | asymmetric | 0/16, -0.86 | — | 0/16, -1.34 |
| byol | row_pc | cifar100n | 2/4, +0.33 | — | 1/4, -0.90 |
| imagenet50 | assignment_max | clean | 0/14, -2.86 | 1/14, -1.62 | 0/14, -4.58 |
| imagenet50 | assignment_max | symmetric | 1/16, -3.15 | 2/16, -1.93 | 0/16, -4.63 |
| imagenet50 | assignment_max | asymmetric | 1/16, -2.20 | 2/16, -2.18 | 0/16, -4.20 |
| imagenet50 | row_max | clean | 3/14, -1.23 | — | 0/14, -2.95 |
| imagenet50 | row_max | symmetric | 3/16, -1.22 | — | 0/16, -2.70 |
| imagenet50 | row_max | asymmetric | 7/16, -0.01 | — | 2/16, -2.02 |
| imagenet50 | assignment_pc | clean | 2/14, -0.90 | 1/14, -2.14 | 0/14, -11.65 |
| imagenet50 | assignment_pc | symmetric | 2/16, -2.19 | 1/16, -3.65 | 0/16, -10.72 |
| imagenet50 | assignment_pc | asymmetric | 1/16, -2.17 | 0/16, -2.89 | 0/16, -11.43 |
| imagenet50 | row_pc | clean | 12/14, +1.24 | — | 0/14, -9.51 |
| imagenet50 | row_pc | symmetric | 11/16, +1.47 | — | 0/16, -7.06 |
| imagenet50 | row_pc | asymmetric | 9/16, +0.72 | — | 0/16, -8.54 |

Fixed-feature clustering and representativeness have established low-budget precedents. TypiClust selects typical examples from underrepresented clusters. Here a different, explicitly tested hypothesis weights targets by possible cluster-to-class identities. [Hacohen, Dekel and Weinshall, ICML 2022](https://proceedings.mlr.press/v162/hacohen22a.html) · [Bodó, Minier and Csató, AISTATS workshop](https://proceedings.mlr.press/v16/bodo11a.html)

Collected 2,928/2,928 evaluator scores. A budget counts once per noise vector, evaluator, order and bank. Per-budget rows preserve ties and underlying reference names. [All paired scores](paired.csv) · [Applied gates](gate.csv) · [Score and decision changes](mechanism.csv) · [Set overlaps](overlap.csv)

## Changes in selected images

| Batch ending at | Completed trajectories | Targets with different weights under one-to-one constraint | Common selections out of 100 on identical history |
|---:|---:|---:|---:|
| 200 | 78 | 88.0% | 61.9 |
| 800 | 78 | 56.2% | 19.3 |
| 1,400 | 78 | 44.3% | 12.6 |

## Symmetric noise under cosine 1NN

Mean change with a paired 95% test-image interval across all 56 budgets and rates. Each image’s correctness difference is averaged over the 56 evaluations before calculating the class-stratified interval. It reflects fixed-history test-image uncertainty. [All 1NN intervals](nearest_interval_summary.csv)

| Bank | Method | vs parent | vs independent rows | vs strongest three |
|---|---|---:|---:|---:|
| byol | assignment_max | +0.44 [+0.12, +0.77] | +0.09 [-0.17, +0.36] | -5.23 [-5.82, -4.64] |
| byol | assignment_pc | -0.99 [-1.32, -0.66] | -0.83 [-1.09, -0.57] | -0.99 [-1.32, -0.66] |
| imagenet50 | assignment_max | +0.61 [-0.04, +1.25] | -0.21 [-0.71, +0.29] | -0.09 [-0.69, +0.50] |
| imagenet50 | assignment_pc | +1.26 [+0.48, +2.03] | +0.62 [-0.07, +1.32] | -2.94 [-4.33, -1.55] |
| simclr | assignment_max | +0.11 [-0.24, +0.47] | -0.55 [-0.86, -0.23] | -1.17 [-1.66, -0.68] |
| simclr | assignment_pc | +0.72 [+0.35, +1.09] | +0.13 [-0.13, +0.38] | +0.63 [+0.27, +1.00] |

The fresh and sealed SimCLR reconstructions share 45,000 eligible training rows. Matching cluster IDs across platforms gives 99.47% agreement. Synthetic annotation draws are independent. Clean and official human labels are shared.

## How closely do clusters match classes?

After freezing all acquisition histories on a bank, we used its clean training labels to measure the best possible cluster-to-class mapping over the eligible pool. This diagnostic never enters acquisition or evaluation.

| Bank | Distinct classes that dominate a cluster | Classes in bank | Best one-to-one accuracy | Independent cluster majority accuracy |
|---|---:|---:|---:|---:|
| fresh_simclr | 82 | 100 | 37.20% | 38.61% |
| simclr | 83 | 100 | 37.19% | 38.61% |
| byol | 85 | 100 | 47.16% | 49.39% |
| imagenet50 | 44 | 50 | 61.54% | 64.44% |

0/78 available settings clear the prespecified joint direct-parent and row-ablation threshold. 0/78 also clear their external panel threshold.
