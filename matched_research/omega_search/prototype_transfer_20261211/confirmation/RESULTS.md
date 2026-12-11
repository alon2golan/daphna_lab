# NPC and weighted NPC prototype family

The family accuracy is the lower of the two portable local-prototype accuracies at each budget, each using the observations retained by its own original NPC/AUM acquisition. Original NPC predictions reproduced their primary hashes at every checkpoint. These two CIFAR banks qualified for this stage. ImageNet50 missed the original promotion rule.

Numbers show mean accuracy gain in percentage points and strict wins across 14 budgets. The first column uses the same strongest available official-test controls as the primary study. The second also allows retained-set 1NN and SimpleShot from both acquisitions. The third uses macro accuracy on 5,000 clean images excluded from the eligible pool, AUM, 13-neighbor geometry and prototypes. On those images the strongest comparator is recomputed from the registered SimpleShot/1NN readouts and three all-purchase acquisition-specific 1NN controls.

| Bank / condition | Official test vs strongest | Official test including both readout controls | Held-out images vs available readouts |
|---|---:|---:|---:|
| byol / clean | +1.26 (13/14) | +1.26 (13/14) | -0.02 (11/14) |
| byol / sym20 | +2.71 (13/14) | +2.05 (12/14) | +0.46 (11/14) |
| byol / sym30 | +3.73 (14/14) | +3.01 (14/14) | +1.19 (13/14) |
| byol / sym40 | +3.38 (14/14) | +2.99 (14/14) | +0.94 (10/14) |
| byol / sym50 | +2.19 (13/14) | +2.10 (13/14) | +0.59 (10/14) |
| byol / cifar100n | +3.41 (14/14) | +2.97 (14/14) | +1.22 (13/14) |
| simclr / clean | +0.66 (11/14) | +0.62 (11/14) | +0.07 (9/14) |
| simclr / sym20 | +1.82 (14/14) | +1.54 (14/14) | +0.73 (14/14) |
| simclr / sym30 | +1.99 (14/14) | +1.76 (14/14) | +0.73 (12/14) |
| simclr / sym40 | +2.78 (14/14) | +1.94 (14/14) | +1.17 (12/14) |
| simclr / sym50 | +1.55 (12/14) | +1.46 (12/14) | +1.28 (11/14) |
| simclr / cifar100n | +1.85 (13/14) | +1.81 (13/14) | +1.18 (12/14) |

The separate held-out images come from the original training split and share the same annotation draws. Some archived native end-to-end classifiers used this split for validation. Their official-test accuracies cannot serve as held-out accuracy, and the released NPC snapshots contain the initial fit state. Only matched predictions on the actual assessment images enter the held-out column. The original official-test comparisons include all available native controls. `paired.csv` and `summary.csv` retain both individual members, their minimum and each reference.
