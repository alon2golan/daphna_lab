# Graph-peer U-Herding on CIFAR-100 SimCLR

At a disagreement with the 50-neighbor graph, the signed rule changes the original calibrated U-Herding weight from 1−m to 1+m. The rescue ablation changes it to 1. On agreement all three use 1−m. All arms use their own history and keep each acquired annotation. Each of the ten original U orders reproduced all 1,400 selections.

The table shows strict wins / matched comparisons and mean accuracy difference in points with the original 300-epoch MLP. The first three columns use 400, 800 and 1,400 labels. The last also includes the shared 100-label start. The best reference is chosen at each budget from original MaxHerding, U-Herding and fixed-radius ProbCover.

| Setting | Signed vs U | Signed vs best reference | Signed vs rescue | Signed vs best, all 4 budgets |
|---|---:|---:|---:|---:|
| Clean | 2/3, -0.03 | 0/3, -0.47 | 1/3, -0.15 | 0/4, -0.82 |
| Symmetric 20–50% | 9/12, +0.24 | 1/12, -1.08 | 5/12, +0.04 | 1/16, -1.35 |
| Asymmetric 20–50% | 6/12, +0.03 | 0/12, -1.60 | 5/12, +0.06 | 0/16, -1.67 |
| CIFAR-100N | 2/3, -0.08 | 1/3, -0.29 | 1/3, -0.08 | 1/4, -0.90 |

0 of ten settings passed both native criteria.

Across the four symmetric-noise rates at 800 labels, the graph predicted the correct class on 27.9% of currently unlabeled images where graph and classifier disagreed. The classifier was correct on 11.6%, and both missed the true class on 60.5%. This diagnostic joins clean benchmark labels only after selection. [Cohort counts](retrospective_cohorts.csv)

[Preregistered formulas and gate](../PROTOCOL.md) · [Paired budget results](paired.csv) · [All and changed budgets, both metrics](regimes.csv) · [Per-condition decisions](gates.csv) · [Order verification](order_hashes.csv) · [Peer and student diagnostics](run_diagnostics.csv)
