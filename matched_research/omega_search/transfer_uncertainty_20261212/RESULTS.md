# Uncertainty that a label could resolve nearby

Independent full-pool CIFAR-100 SimCLR, original evaluation MLP. Strict wins / four budgets, then mean gain in percentage points. The 100-label initialization is shared with the parent. Each subsequent batch fits its own acquisition classifier.

| Dataset and features | Labels | vs plain ProbCover | vs uncertainty at the target | vs mean neighbor uncertainty | vs best Max/U/ProbCover |
|---|---|---:|---:|---:|---:|
| ProbCover | Clean | 3/4, +0.24 | 1/4, +0.02 | 2/4, -0.04 | 3/4, +0.24 |
| ProbCover | symmetric 20% | 3/4, +0.76 | 3/4, +0.38 | 2/4, +0.22 | 3/4, +0.67 |
| ProbCover | symmetric 30% | 1/4, -0.11 | 2/4, +0.00 | 0/4, -0.55 | 1/4, -0.11 |
| ProbCover | symmetric 40% | 1/4, -0.12 | 2/4, +0.40 | 1/4, +0.22 | 1/4, -0.14 |
| ProbCover | symmetric 50% | 2/4, +0.16 | 2/4, +0.24 | 2/4, +0.10 | 2/4, +0.16 |
| ProbCover | asymmetric 20% | 2/4, -0.18 | 2/4, +0.16 | 2/4, +0.05 | 2/4, -0.18 |
| ProbCover | asymmetric 30% | 0/4, -0.66 | 2/4, +0.04 | 0/4, -0.51 | 0/4, -0.66 |
| ProbCover | asymmetric 40% | 1/4, -0.14 | 1/4, -0.11 | 2/4, +0.43 | 1/4, -0.14 |
| ProbCover | asymmetric 50% | 2/4, -0.09 | 3/4, +0.99 | 2/4, +0.12 | 2/4, -0.09 |
| ProbCover | CIFAR-100N human | 3/4, +1.15 | 2/4, +0.01 | 2/4, +0.17 | 2/4, +0.15 |

| Dataset and features | Labels | vs plain MaxHerding | vs uncertainty at the target | vs mean neighbor uncertainty | vs best Max/U/ProbCover |
|---|---|---:|---:|---:|---:|
| MaxHerding | Clean | 1/4, -0.30 | 0/4, -0.62 | 0/4, -0.33 | 0/4, -1.08 |
| MaxHerding | symmetric 20% | 3/4, +0.33 | 2/4, -0.04 | 3/4, +0.62 | 1/4, -1.39 |
| MaxHerding | symmetric 30% | 2/4, +0.23 | 1/4, +0.24 | 1/4, +0.24 | 1/4, -1.01 |
| MaxHerding | symmetric 40% | 1/4, -0.13 | 1/4, -0.10 | 2/4, +0.27 | 1/4, -1.47 |
| MaxHerding | symmetric 50% | 2/4, +0.03 | 3/4, +0.61 | 1/4, -0.15 | 0/4, -1.20 |
| MaxHerding | asymmetric 20% | 2/4, +0.62 | 3/4, +0.69 | 3/4, +0.63 | 1/4, -1.03 |
| MaxHerding | asymmetric 30% | 2/4, +0.56 | 2/4, -0.01 | 3/4, +0.47 | 0/4, -2.46 |
| MaxHerding | asymmetric 40% | 3/4, +0.51 | 3/4, +0.54 | 3/4, +0.80 | 0/4, -2.01 |
| MaxHerding | asymmetric 50% | 3/4, +0.60 | 3/4, +0.44 | 3/4, +0.44 | 0/4, -1.50 |
| MaxHerding | CIFAR-100N human | 3/4, +0.66 | 3/4, +0.45 | 3/4, +0.40 | 3/4, -0.39 |

Over symmetric 20–50%, ProbCover wins 7/16, +0.14 pp against the strongest three and 5/16, −0.002 pp against ordinary neighborhood uncertainty. Gaussian MaxHerding wins 3/16, −1.27 pp against the strongest three. All 240 native and 840 raw 1NN candidate checkpoints were measured.

[Exact formula and references](PROTOCOL.md) · [Paired native and 1NN results](fresh_simclr/paired.csv)
