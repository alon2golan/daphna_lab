# How much can each labeled image borrow from its cell?

All 624 planned classifier checkpoints finished. On the subsets with identical archived controls, all 424 base classifier accuracies and ordered labeled memberships reproduced exactly. Four budgets were evaluated at 100, 400, 800, and 1,400 labels. Each table entry gives strict wins out of 16 symmetric 20–50% cells and mean accuracy change in percentage points.

| Ordinary MaxHerding labels | Improved SimpleShot vs original SimpleShot | With local covariance vs original local prototype | Local version vs strongest recorded external classifier/system |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 16/16, +0.82 | 13/16, +0.20 | 7/16, −0.53 |
| CIFAR-100 SimCLR | 16/16, +0.79 | 5/16, −0.09 | 0/16, −1.41 |
| Same SimCLR training images, independent synthetic annotations | 16/16, +0.69 | 7/16, −0.03 | 0/16, −1.59 |
| ImageNet50 BYOL | 16/16, +1.87 | 15/16, +0.66 | 8/16, −0.40 |

The SimpleShot gain repeated across all four banks/draws. On ImageNet50 the local version lost by 0.20 pp on average to the strongest of the unchanged vector, the pure cell direction and a fixed half-blend. The best single result against external systems came from ordinary ProbCover labels on CIFAR BYOL with the local classifier, 13/16 and +1.13 pp. Most of that advantage was already present with the unchanged local classifier. The cell update contributed +0.17 pp vs that direct control. The original and fresh panels have different available methods as specified in their paired files. [Formula and references](PROTOCOL.md) · [All four classifier arms and comparison panels](paired.csv) · [Replayed controls](replay.csv)
