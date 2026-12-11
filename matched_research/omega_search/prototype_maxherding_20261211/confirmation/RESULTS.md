# Independent noisy-label confirmations on fixed MaxHerding purchases

Two fresh annotation draws on the same feature banks and official clean test images. Each draw changes the noisy observations. Purchases and the classifier seed stay fixed. The primary rates are 20%, 30% and 40%. The 50% rate is secondary. Clean and human vectors are fixed and appear once in the parent study.

Local geometry, full annotation hashes, all 1,344 purchase-and-label memberships and all 336 cheap prototype checkpoints were verified. Available own native readouts 104/288 (256 distinct fits when complete). The two ImageNet50 ProbCover modes have identical purchased images and observed labels, and share a native fit.

The local head passes the prespecified 14-budget, +0.5 pp/12-win screen against same-label SimpleShot and all four fixed raw galleries in all 24 bank/rate/draw settings. The four-budget native criterion requires +0.50 pp and at least three wins on each draw. A dash marks an incomplete native control set. Each entry below gives mean pp and strict wins out of four against the strongest control available at each budget.

| Bank | Rate | Draw 2026121201 | Draw 2026121202 | Both complete and pass |
|---|---|---:|---:|---|
| byol | sym20 | — | +3.90 (4/4) | pending |
| byol | sym30 | — | — | pending |
| byol | sym40 | — | — | pending |
| byol | sym50 | — | — | pending |
| imagenet50 | sym20 | — | +3.26 (3/4) | pending |
| imagenet50 | sym30 | — | — | pending |
| imagenet50 | sym40 | — | — | pending |
| imagenet50 | sym50 | — | — | pending |
| simclr | sym20 | +2.80 (4/4) | +3.62 (4/4) | yes |
| simclr | sym30 | — | — | pending |
| simclr | sym40 | — | — | pending |
| simclr | sym50 | — | — | pending |

## Stricter comparison with three additional published readouts

The gallery envelope is expanded with centered angular prototypes, Wu weighted kNN and Hu PT+NCM, computed from the same MaxHerding purchases. Counts give passing bank/rate/draw scopes among those with all three readouts.

| Bank | Passing scopes | Range of mean gains (pp) |
|---|---:|---:|
| byol | 8/8 | +2.20 to +2.71 |
| simclr | 8/8 | +1.07 to +1.56 |

Fully paired stricter native comparisons available for 3/24 draw/condition scopes. Per-scope results use the separate reference best_available_with_readouts in summary.csv.

The two CIFAR banks require original Max, both fixed/calibrated ProbCover, released adaptive U, full-pool U, original NPC and Weighted NPC at each native checkpoint for a completed gate. ImageNet50 requires both U variants, Max and both ProbCover policies; none of the fresh ImageNet50 NPC/Weighted NPC acquisitions was measured. The per-budget file retains the current partial envelope and names its winning control. Availability and the explicit matched local-minus-global ablation are in the accompanying CSVs. Fixed splits and one classifier seed limit inference to annotation-draw robustness.
