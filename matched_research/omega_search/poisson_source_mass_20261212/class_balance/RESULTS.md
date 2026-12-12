# Split Voronoi source weights by observed class

Preserving class totals recovered +0.31 pp over raw source mass on the four ImageNet50 symmetric checkpoints. Its gain over uniform-source Poisson was -0.82 pp and it beat the full panel 0/16 times. This failed the cross-dataset criterion.

Within-class weighting preserves the original total strength in every class. Class-only weighting changes only those totals. Both use the original finite solver, stopping time and held-out extension. Every row passed a replay of the original unit and raw weights. [Prospective formulas](PROTOCOL.md).

Each cell gives strict wins/comparisons and mean percentage-point gain at the four primary budgets. The full panel includes the two native source controls, local/global prototypes, Iscen diffusion, both published and matched Correct & Smooth for each head, plus the MaxHerding, U-Herding and ProbCover MLPs.

| Bank and setting | Within vs unit | Class-only vs unit | Within vs raw | Within vs class-only | Within vs full panel |
|---|---:|---:|---:|---:|---:|
| fresh, clean | 2/4, -0.02 | 0/4, -0.61 | 4/4, +0.64 | 4/4, +0.58 | 0/4, -0.52 |
| fresh, symmetric | 3/16, -0.30 | 0/16, -0.82 | 15/16, +0.62 | 14/16, +0.52 | 0/16, -3.19 |
| fresh, asymmetric | 4/16, -0.20 | 1/16, -0.36 | 14/16, +0.36 | 10/16, +0.16 | 0/16, -0.96 |
| fresh, cifar100n | 2/4, +0.04 | 0/4, -0.66 | 3/4, +0.69 | 3/4, +0.71 | 1/4, -1.21 |
| simclr, clean | 2/4, -0.02 | 0/4, -0.61 | 4/4, +0.64 | 4/4, +0.58 | 0/4, -0.52 |
| simclr, symmetric | 2/16, -0.46 | 0/16, -0.72 | 15/16, +0.57 | 12/16, +0.26 | 1/16, -3.60 |
| simclr, asymmetric | 7/16, -0.08 | 1/16, -0.40 | 15/16, +0.40 | 11/16, +0.32 | 4/16, -0.72 |
| simclr, cifar100n | 2/4, +0.04 | 0/4, -0.66 | 3/4, +0.69 | 3/4, +0.71 | 1/4, -1.21 |
| imagenet50, clean | 0/4, -0.30 | 0/4, -0.65 | 3/4, +0.30 | 3/4, +0.35 | 0/4, -0.63 |
| imagenet50, symmetric | 4/16, -0.82 | 0/16, -0.81 | 12/16, +0.31 | 11/16, -0.01 | 0/16, -2.90 |
| imagenet50, asymmetric | 6/16, -0.22 | 2/16, -0.98 | 13/16, +0.66 | 13/16, +0.76 | 2/16, -1.97 |
| stl21, clean | 1/4, -0.16 | 0/4, -1.55 | 4/4, +1.05 | 4/4, +1.39 | 0/4, -3.20 |
| stl21, symmetric | 5/16, -0.49 | 1/16, -0.90 | 15/16, +0.90 | 12/16, +0.42 | 0/16, -3.24 |
| stl21, asymmetric | 10/16, +0.57 | 4/16, -1.63 | 13/16, +1.30 | 13/16, +2.20 | 4/16, -1.73 |
| stl22, symmetric | 2/16, -0.89 | 1/16, -0.60 | 15/16, +0.64 | 9/16, -0.28 | 0/16, -2.29 |
| stl22, asymmetric | 8/16, -0.61 | 3/16, -1.82 | 12/16, +1.43 | 11/16, +1.21 | 0/16, -5.47 |

## All 14 budgets against the unit-strength parent

| Bank and order | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed human CIFAR-100N |
|---|---:|---:|---:|---:|
| fresh, maxherding | 8/14, +0.05 | 14/56, -0.30 | 17/56, -0.16 | 6/14, -0.13 |
| fresh, probcover | 4/14, -0.20 | 7/56, -0.51 | 8/56, -0.58 | 5/14, -0.17 |
| imagenet50, maxherding | 3/14, -0.19 | 19/56, -0.47 | 17/56, -0.26 | — |
| simclr, maxherding | 8/14, +0.05 | 5/56, -0.54 | 27/56, -0.02 | 6/14, -0.13 |
| stl21, maxherding | 3/14, -0.17 | 16/56, -0.75 | 31/56, +0.15 | — |
| stl22, maxherding | — | 13/56, -0.35 | 30/56, -0.49 | — |

[All 14-budget comparisons](paired.csv) · [Separate noise rates and orders](summary.csv) · [Prospective screen](decision.json).
