# NPC class prototypes across feature banks

All models use the original NPC purchase histories and released AUM masks for the prototype arm. The portable predictor normalizes features, estimates the fractional covariance transform from nearby eligible training examples, and chooses the closest retained class prototype by cosine. The global prototype differs only in the source of covariance. All official test sets are balanced across classes, so macro accuracy equals ordinary accuracy. There is one selection/noise seed per setting and budgets are nested.

The first two columns compare whole pipelines with the strongest available named control at each budget. This includes published acquisition policies on independently purchased labels and published readouts on identical retained NPC labels. The last two columns hold acquisition and the AUM-retained labels fixed. All gaps are percentage points.

| Bank / condition | vs strongest, 100–1,400 (wins) | vs strongest, 100–400 | vs original NPC head, 100–1,400 | vs global prototype, 100–1,400 (wins) |
|---|---:|---:|---:|---:|
| byol / clean | +2.12 (14/14) | +3.09 | +6.19 | +0.19 (9/14) |
| byol / sym20 | +3.23 (14/14) | +2.98 | +7.11 | +0.29 (8/14) |
| byol / sym30 | +3.85 (14/14) | +3.62 | +7.58 | +0.52 (13/14) |
| byol / sym40 | +3.93 (14/14) | +3.70 | +8.21 | +0.86 (13/14) |
| byol / sym50 | +3.67 (14/14) | +3.21 | +7.88 | +0.96 (14/14) |
| byol / cifar100n | +3.70 (14/14) | +3.35 | +8.65 | +0.76 (14/14) |
| simclr / clean | +0.80 (11/14) | +0.59 | +3.62 | -0.55 (2/14) |
| simclr / sym20 | +1.94 (14/14) | +1.82 | +4.26 | -0.26 (4/14) |
| simclr / sym30 | +2.25 (14/14) | +1.80 | +4.50 | -0.32 (4/14) |
| simclr / sym40 | +2.82 (14/14) | +2.02 | +5.44 | -0.15 (6/14) |
| simclr / sym50 | +2.07 (13/14) | +1.06 | +4.48 | -0.15 (7/14) |
| simclr / cifar100n | +2.12 (13/14) | +1.34 | +4.98 | -0.44 (3/14) |
| imagenet50 / clean | -8.11 (0/14) | -11.47 | +5.78 | +3.00 (14/14) |
| imagenet50 / sym20 | -8.00 (1/14) | -8.35 | +7.44 | +4.36 (14/14) |
| imagenet50 / sym30 | -18.58 (0/14) | -12.70 | +6.62 | +5.45 (14/14) |
| imagenet50 / sym40 | -33.57 (0/14) | -14.42 | +4.55 | +4.35 (14/14) |
| imagenet50 / sym50 | -36.51 (1/14) | -15.86 | +3.10 | +3.10 (14/14) |

The local-versus-global ablation is positive in all five ImageNet50 settings, yet independent acquisition baselines are stronger there. For example, at 50% symmetric noise the original ImageNet50 AUM mask kept only 24 of 1,400 purchases and represented 13 of 50 classes. On CIFAR-100 the local component adds more on noisy BYOL than on SimCLR. On SimCLR global covariance wins the direct all-budget mean in every setting.

The historical +8.61 pp vs NPC and +1.38 pp vs matched global used Hellinger inputs, budgets 100–400, three separate BYOL acquisition seeds, and symmetric 30–50% noise. The present primary uses the same no-root rule on every bank. All three checked banks had nonnegative coordinates, allowing the original Hellinger version as a separate secondary result. `paired.csv` contains both variants and every available named baseline. `summary.csv` distinguishes full curves and the 100–400 diagnostic. `availability.csv` reports the measured budget list for each external control.

Conditional follow-up uses the smaller of two accuracies obtained from NPC and weighted NPC, with a separate test on validation images held out of acquisition and geometry. See [family and held-out results](confirmation/RESULTS.md).

## Available native controls

Controls below have fewer than 14 measured checkpoints in at least one condition. Counts are the minimum and maximum among those incomplete conditions. The remaining native controls have all 14.

| Bank | Control | Measured budgets |
|---|---|---:|
| byol | pc_calibrated | 4–9 |
| imagenet50 | released_uherding | 0–0 |
| imagenet50 | typiclust | 1–1 |
| simclr | pc_calibrated | 4–9 |
| simclr | released_uherding | 0–0 |
| simclr | typiclust | 0–0 |
