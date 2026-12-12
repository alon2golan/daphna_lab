# Neighborhood agreement in original NPC

Source, annotations, both AUM passes and the 500-epoch evaluator match within each pair. The only change is the acquisition vote. Strict wins / measured budgets and mean gain in percentage points follow. Every budget runs from 100 through 1,400 by 100.

| Dataset and features | Labels | vs paired original NPC | vs best Max/U/ProbCover | vs best of eight published systems |
|---|---|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 8/14, +0.35 | 0/14, -3.39 | 0/14, -3.39 |
| CIFAR-100 BYOL | symmetric 20% | 11/14, +1.22 | 10/14, +0.12 | 5/14, -0.68 |
| CIFAR-100 BYOL | symmetric 30% | 13/14, +1.13 | 12/14, +0.83 | 8/14, -0.01 |
| CIFAR-100 BYOL | symmetric 40% | 13/14, +1.21 | 12/14, +1.43 | 12/14, +0.62 |
| CIFAR-100 BYOL | symmetric 50% | 9/14, +0.01 | 11/14, +2.19 | 8/14, -0.48 |
| CIFAR-100 BYOL | asymmetric 20% | 7/14, +0.10 | 1/14, -1.80 | 0/14, -1.85 |
| CIFAR-100 BYOL | asymmetric 30% | 10/14, +0.11 | 6/14, -0.77 | 3/14, -1.39 |
| CIFAR-100 BYOL | asymmetric 40% | 1/14, -1.70 | 0/14, -2.43 | 0/14, -2.78 |
| CIFAR-100 BYOL | asymmetric 50% | 3/14, -1.69 | 0/14, -3.71 | 0/14, -3.98 |
| CIFAR-100 BYOL | CIFAR-100N human | 14/14, +2.14 | 11/14, +1.31 | 11/14, +0.39 |
| CIFAR-100 SimCLR | Clean | 12/14, +0.65 | 0/14, -2.16 | 0/14, -2.27 |
| CIFAR-100 SimCLR | symmetric 20% | 11/14, +0.57 | 11/14, +1.06 | 10/14, -0.28 |
| CIFAR-100 SimCLR | symmetric 30% | 10/14, +0.74 | 12/14, +1.38 | 6/14, -0.12 |
| CIFAR-100 SimCLR | symmetric 40% | 10/14, +0.93 | 11/14, +0.55 | 3/14, -0.69 |
| CIFAR-100 SimCLR | symmetric 50% | 9/14, +0.27 | 9/14, +1.99 | 6/14, -0.20 |
| CIFAR-100 SimCLR | asymmetric 20% | 8/14, -0.20 | 2/14, -0.94 | 1/14, -1.21 |
| CIFAR-100 SimCLR | asymmetric 30% | 3/14, -1.13 | 1/14, -2.12 | 0/14, -2.43 |
| CIFAR-100 SimCLR | asymmetric 40% | 9/14, +0.38 | 5/14, -0.29 | 3/14, -0.72 |
| CIFAR-100 SimCLR | asymmetric 50% | 6/14, +0.03 | 0/14, -2.33 | 0/14, -2.61 |
| CIFAR-100 SimCLR | CIFAR-100N human | 6/14, +0.07 | 5/14, -0.66 | 4/14, -1.18 |
| ImageNet50 BYOL | Clean | 9/14, +0.27 | 0/14, -13.01 | 0/14, -13.61 |
| ImageNet50 BYOL | symmetric 20% | 11/14, +6.85 | 0/14, -14.68 | 0/14, -15.44 |
| ImageNet50 BYOL | symmetric 30% | 10/14, +4.18 | 0/14, -21.01 | 0/14, -21.90 |
| ImageNet50 BYOL | symmetric 40% | 9/14, -1.93 | 0/14, -43.38 | 0/14, -43.60 |
| ImageNet50 BYOL | symmetric 50% | 6/14, -2.52 | 0/14, -41.26 | 0/14, -41.99 |
| ImageNet50 BYOL | asymmetric 20% | 12/14, +6.57 | 0/14, -33.25 | 0/14, -33.63 |
| ImageNet50 BYOL | asymmetric 30% | 8/14, +2.35 | 0/14, -43.44 | 0/14, -44.30 |
| ImageNet50 BYOL | asymmetric 40% | 5/14, -1.43 | 0/14, -38.42 | 0/14, -39.38 |
| ImageNet50 BYOL | asymmetric 50% | 13/14, +3.97 | 0/14, -29.97 | 0/14, -32.22 |

All 406 paired checkpoints finished. On both CIFAR-100 feature banks all 280 unit-weight replays reproduced the archived order, retained mask, original classifier accuracy and 1NN accuracy. On ImageNet50 72/126 reproduced both order and mask. The table compares the candidate to the unit-weight rerun. The temporary Streamlit chart uses the archived NPC curve and flags affected selections.

Across symmetric 20–50%, the method gained 0.89 pp on CIFAR-100 BYOL, 0.63 pp on CIFAR-100 SimCLR and 1.65 pp on ImageNet50 BYOL against the rerun. Against the strongest of eight at each budget, the corresponding differences were −0.14, −0.32 and −30.73 pp.

[Protocol and released implementation](PROTOCOL.md) · [Paired scores](paired.csv) · [Unit replays](replay.csv)
