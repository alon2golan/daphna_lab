# Classifier leverage in released U-Herding

This study changes the original target ambiguity to ambiguity times leverage in the existing MLP's hidden features. The contemporary released margin, hidden-leverage-only and raw-feature margin-times-leverage arms have their own matched trajectories. Full pool size, original candidate subsampling and adaptive bandwidth distinguish this reference from the fixed-bandwidth full-pool U variant.

Measured 1540 of 2,128 planned method, metric, budget and setting cells. The table uses only complete native 200–1,400-label scopes and reports strict wins / paired cells and mean gain in points. The eight-control comparison requires all eight references in every matched cell.

| Dataset and regime | vs released margin rerun | vs published eight | vs hidden leverage | vs raw-feature product |
|---|---:|---:|---:|---:|
| imagenet50, Clean | 5/13, -0.23 | 4/13, -0.25 | 13/13, +8.29 | 9/13, +0.12 |
| imagenet50, Symmetric 20–50% | 2/52, -2.71 | 2/52, -3.30 | 50/52, +6.48 | 3/52, -2.57 |
| imagenet50, Asymmetric 20–50% | 8/52, -2.69 | 4/52, -3.41 | 46/52, +5.06 | 2/52, -3.64 |
| simclr, Clean | 2/13, -0.58 | 0/13, -1.76 | 12/13, +3.16 | 5/13, -0.04 |
| simclr, Symmetric 20–50% | pending | pending | pending | pending |

A condition qualifies after 13 budgets if the hidden-feature product wins at least seven and gains at least +0.50 points against both the contemporaneous release and the strongest of eight, with a positive average against each ablation. A synthetic family requires three qualifying rates. The completed condition counts follow.

- imagenet50, Clean: 0/1 completed conditions qualified (1 planned).
- imagenet50, Symmetric 20–50%: 0/4 completed conditions qualified (4 planned).
- imagenet50, Asymmetric 20–50%: 0/4 completed conditions qualified (4 planned).
- simclr, Clean: 0/1 completed conditions qualified (1 planned).

## Measured coverage

The counts below include all four methods. A condition is complete for a decision only when the 13 post-initial MLP budgets are paired against both references and both ablations.

| Bank | Native MLP scores | Cosine 1NN scores | Complete conditions |
|---|---:|---:|---:|
| imagenet50 | 504/504 | 504/504 | 9/9 |
| simclr | 98/560 | 434/560 | 1/10 |

[Protocol and formulas](PROTOCOL.md) · [Every measured difference](paired.csv) · [All budget scopes](regimes.csv) · [Per-condition decision](decisions.csv) · [Missing budgets by arm](coverage.csv) · [Scheduler receipts](jobs.csv)
