# Transfer uncertainty in released U-Herding

Each selected image can help its 13 closest raw-feature neighbors to the extent their current prediction is uncertain and their class probabilities agree with its own. The experiment substitutes this target weight inside the original released adaptive selector. The point and neighbor least-confidence arms and an unchanged released-margin rerun have their own independent acquisition trajectories. [Formulas, example and frozen decisions](PROTOCOL.md).

Collected 464 of 464 four-budget neural evaluation cells and 1624 of 1,624 raw 1NN cells across the three original banks. A shared cold start makes 100-label candidate–parent comparisons exact ties when evaluated with the same classifier.

The released parent itself, compared at these four budgets to the strongest of the other seven original methods, wins 9/16 symmetric-noise cells on ImageNet50 (+0.16 pp), 3/16 on CIFAR SimCLR (−2.99 pp), and 0/16 on CIFAR BYOL (−4.21 pp). These are prior parent scores. [Published control comparison by regime](published_parent_headroom.csv).

687 of 696 cold-start and rerun-parent scores reproduced the same ordered images, observed labels and accuracy as the archive. [Trajectory checks](order_checks.csv) · [Parent replay](parent_replay.csv).

The first ordered-history differences occurred on imagenet50 sym50 at 800 labels. The matched comparison uses the live unmodified margin rerun on the same hardware as each candidate. The eight-method comparison retains the independent archived U-Herding scores.

Native four-budget evaluations. Each entry gives strict wins / comparison count and mean accuracy-point gain. A dash means that the relevant comparison has yet to cover the complete regime. The full reference panel requires all eight registered published methods in the same cell, including both original NPC classifiers.

| Original bank | Condition | vs rerun U | vs best three | vs best eight | vs neighbor confidence | vs point confidence |
|---|---|---:|---:|---:|---:|---:|
| imagenet50 | clean | 0/4, -2.99 | 1/4, -2.30 | 0/4, -2.99 | 0/4, -1.09 | 0/4, -2.08 |
| imagenet50 | symmetric | 7/16, +0.10 | 6/16, +0.14 | 4/16, -0.43 | 6/16, -0.38 | 3/16, -0.69 |
| imagenet50 | asymmetric | 5/16, -0.82 | 9/16, +0.13 | 5/16, -1.17 | 5/16, -0.76 | 3/16, -1.20 |
| byol | clean | 1/4, -1.59 | 0/4, -4.08 | 0/4, -4.08 | 1/4, -0.55 | 1/4, -1.06 |
| byol | symmetric | 1/16, -2.04 | 0/16, -5.26 | 0/16, -6.25 | 6/16, -0.41 | 1/16, -1.78 |
| byol | asymmetric | 4/16, -0.52 | 4/16, -1.52 | 0/16, -1.95 | 8/16, +0.74 | 8/16, +0.06 |
| byol | human | 1/4, -0.42 | 0/4, -2.95 | 0/4, -3.32 | 0/4, -1.05 | 0/4, -0.92 |
| simclr | clean | 1/4, -1.14 | 0/4, -2.04 | 0/4, -2.15 | 0/4, -0.97 | 1/4, -0.80 |
| simclr | symmetric | 9/16, +0.31 | 3/16, -1.40 | 0/16, -2.83 | 9/16, +0.30 | 7/16, +0.47 |
| simclr | asymmetric | 8/16, +0.50 | 5/16, -0.64 | 1/16, -1.31 | 8/16, +0.22 | 8/16, +0.04 |
| simclr | human | 0/4, -1.28 | 0/4, -2.29 | 0/4, -2.87 | 0/4, -0.76 | 0/4, -1.19 |

### Simpler weights on symmetric 20–50% noise

The two confidence controls use the same native selector and classifier. Point confidence is one minus the highest predicted probability. Neighbor confidence averages that quantity over the 13 nearest training images. Each entry includes all four budgets, including the shared cold start.

| Bank | Weight | vs rerun U | vs best three | vs best eight |
|---|---|---:|---:|---:|
| imagenet50 | point_conf | 10/16, +0.78 | 10/16, +0.82 | 8/16, +0.25 |
| imagenet50 | neighbor_conf | 7/16, +0.48 | 9/16, +0.52 | 6/16, -0.06 |
| byol | point_conf | 4/16, -0.26 | 0/16, -3.48 | 0/16, -4.46 |
| byol | neighbor_conf | 1/16, -1.64 | 0/16, -4.86 | 0/16, -5.84 |
| simclr | point_conf | 6/16, -0.16 | 3/16, -1.87 | 0/16, -3.30 |
| simclr | neighbor_conf | 7/16, +0.02 | 3/16, -1.70 | 0/16, -3.12 |

[Scheduler receipts](jobs.csv) · [All present paired results](paired.csv) · [Results by regime](summary.csv) · [Prospective gate outcomes](decisions.csv).
