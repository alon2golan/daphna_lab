# Classifier leverage in released U-Herding

This study changes the original target ambiguity to ambiguity times leverage in the existing MLP's hidden features. The contemporary released margin, hidden-leverage-only and raw-feature margin-times-leverage arms have their own matched trajectories. Full pool size, original candidate subsampling and adaptive bandwidth distinguish this reference from the fixed-bandwidth full-pool U variant.

Measured 434 of 2,128 planned method, metric, budget and setting cells. The table uses only complete native 200–1,400-label scopes and reports strict wins / paired cells and mean gain in points. The eight-control comparison requires all eight references in every matched cell.

| Dataset and regime | vs released margin rerun | vs published eight | vs hidden leverage | vs raw-feature product |
|---|---:|---:|---:|---:|
| imagenet50, Clean | 5/13, -0.23 | 4/13, -0.25 | 13/13, +8.29 | 9/13, +0.12 |
| imagenet50, Symmetric 20–50% | pending | pending | pending | pending |

A condition qualifies after 13 budgets if the hidden-feature product wins at least seven and gains at least +0.50 points against both the contemporaneous release and the strongest of eight, with a positive average against each ablation. A synthetic family requires three qualifying rates. The completed condition counts follow.

- imagenet50, Clean: 0/1 completed conditions qualified (1 planned).
- imagenet50, Symmetric 20–50%: 0/2 completed conditions qualified (4 planned).

[Protocol and formulas](PROTOCOL.md) · [Every measured difference](paired.csv) · [All budget scopes](regimes.csv) · [Per-condition decision](decisions.csv) · [Scheduler receipts](jobs.csv)
