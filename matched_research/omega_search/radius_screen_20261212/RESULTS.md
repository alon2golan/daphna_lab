# Plain ProbCover radius sensitivity

**This is exploratory tuning on the clean test set.** For each dataset and encoder, rank radii by the arithmetic mean of clean cosine 1NN accuracy at 100, 200, …, 1,400 labels. Use the selected radius for all conditions. The selections use no labels. The choice of radius uses test outcomes, so this comparison cannot serve as independent confirmation.

| Dataset and features | Selected radius | Mean clean 1NN | Change vs 0.65 | Isolated targets | Classes at 100 | Classes at 1,400 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 0.60 | 54.631% | +0.101 pp | 44.20% | 71 | 100 |
| CIFAR-100 SimCLR | 0.65 | 45.010% | 0.000 pp | 44.96% | 60 | 100 |
| ImageNet50 BYOL | 0.85 | 76.006% | +5.780 pp | 6.19% | 47 | 50 |

An isolated target appears only in its own ball. The strongest radius effect is on ImageNet50, where 0.65 leaves 66.29% isolated and the first 100 selections cover 37 classes. At 0.85, plain ProbCover beats 0.65 at 14/14 clean budgets, 56/56 symmetric checkpoints (+3.97 pp), and 56/56 asymmetric checkpoints (+4.00 pp). It still wins only 5/14 clean budgets (−0.15 pp) against the pointwise strongest of fixed ProbCover, MaxHerding and classifier U-Herding. At 0.80 it scores 75.963%, only 0.043 pp below 0.85.

On CIFAR-100 BYOL the clean-tuned radius wins 9/14 clean budgets vs 0.65. It loses all 56 symmetric pairs on the fixed synthetic draw (−2.25 pp) and wins 25/56 asymmetric pairs (−0.13 pp). Under the official fixed human CIFAR-100N annotations, the BYOL change wins 8/14 (+0.15 pp), with one tie. SimCLR selects the existing radius, so every pair ties. Both CIFAR banks use the same official full-length human vector after checking all 50,000 clean training labels against the feature bank. Test labels remain clean.

## Reproducibility

The grid is 0.45–1.00 by 0.05 on each bank. For the newly computed graphs, normalize the eligible training features and include exactly those targets with float32 Euclidean distance strictly below the radius. A blocked triangular calculation stores each edge's smallest eligible radius. Greedy plain ProbCover adds the center with the largest count of uncovered targets, breaking ties by the lowest eligible row. Decrement adjacent scores once for every target it newly covers.

The existing graphs take precedence at 0.65 and at the archived calibrated values of 0.50 for both CIFAR banks and 0.65 for ImageNet50. All calibrated and original 1,400-image orders, annotation hashes, labeled memberships and 1NN accuracies replay exactly. A reconstruction compared with the archived graphs had two directed boundary differences at SimCLR 0.65, within 0.00000025 of the threshold. That comparison used the original pinned graph. The other four distinct archived graphs matched down to every edge.

Five of 36 orders cover the entire eligible set before 1,400 labels. At radii 0.95 and 1.00 this happens at 794 and 440 on CIFAR BYOL, 899 and 387 on SimCLR. ImageNet50 exhausts 1.00 at 510. Their actual orders remain saved. These five do not contribute scores or rankings. The other 31 orders give 4,186 measurements.

[Rankings](rankings.csv) · [All budgets, isolated targets and class counts](class_counts.csv) · [Each noise rate](conditions.csv) · [Regimes](regimes.csv) · [Paired scores at the selected radii](paired_winners.csv)

Run `geometry.py simclr byol imagenet50`, then `sweep.py simclr byol imagenet50`, `tables.py`, `class_counts.py` and `verify.py` with the same local Python environment as the selection pilot. Each bank has its own accuracy and order files. The three best complete radius graphs for each bank are cached outside Git at `/private/tmp/selection-pilot-20261212/radius_screen_20261212/<bank>/pc_rNNN/graph.npz`, with the radius in hundredths. The [matched follow-up](../radius_winners_20261212/PROTOCOL.md) uses the same graph for plain, shared and delegated votes.
