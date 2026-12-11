# Independent noisy-label confirmations on fixed MaxHerding purchases

Two fresh annotation draws on the same feature banks and official clean test images. Each draw changes the noisy observations. Purchases and the classifier seed stay fixed. The primary rates are 20%, 30% and 40%. The 50% rate is secondary. Clean and human vectors are fixed and appear once in the parent study.

Local geometry, full annotation hashes, all 1,344 purchase-and-label memberships and all 336 cheap prototype checkpoints were verified. Available own native readouts 288/288 (256 distinct fits when complete). The two ImageNet50 ProbCover modes have identical purchased images and observed labels, and share a native fit.

The local head passes the prespecified 14-budget, +0.5 pp/12-win screen against same-label SimpleShot and all four fixed raw galleries in all 24 bank/rate/draw settings. The four-budget native criterion requires +0.50 pp and at least three wins on each draw. A dash marks an incomplete native control set. Each entry below gives mean pp and strict wins out of four against the strongest control available at each budget.

| Bank | Rate | Draw 2026121201 | Draw 2026121202 | Both complete and pass |
|---|---|---:|---:|---|
| byol | sym20 | +4.20 (4/4) | +3.90 (4/4) | yes |
| byol | sym30 | +3.59 (4/4) | +2.70 (4/4) | yes |
| byol | sym40 | +3.38 (4/4) | +3.83 (4/4) | yes |
| byol | sym50 | +3.25 (4/4) | +3.50 (4/4) | yes |
| imagenet50 | sym20 | +4.38 (4/4) | +3.26 (3/4) | yes |
| imagenet50 | sym30 | +5.02 (4/4) | +4.65 (4/4) | yes |
| imagenet50 | sym40 | +4.42 (4/4) | +4.92 (4/4) | yes |
| imagenet50 | sym50 | +4.58 (4/4) | +4.18 (4/4) | yes |
| simclr | sym20 | +2.80 (4/4) | +3.62 (4/4) | yes |
| simclr | sym30 | +1.82 (4/4) | +3.55 (4/4) | yes |
| simclr | sym40 | +3.09 (4/4) | +3.86 (4/4) | yes |
| simclr | sym50 | +1.17 (3/4) | +2.29 (4/4) | yes |

## Stricter comparison with three additional published readouts

The gallery envelope is expanded with centered angular prototypes, Wu weighted kNN and Hu PT+NCM, computed from the same MaxHerding purchases. Counts give passing bank/rate/draw scopes among those with all three readouts.

| Bank | Passing scopes | Range of mean gains (pp) |
|---|---:|---:|
| byol | 8/8 | +2.20 to +2.71 |
| imagenet50 | 8/8 | +2.34 to +3.23 |
| simclr | 8/8 | +1.07 to +1.56 |

Fully paired stricter native comparisons available for 24/24 draw/condition scopes. Among completed scopes, 24 pass and 94/96 native-budget differences favor the local classifier. Per-scope results use the separate reference best_available_with_readouts in summary.csv.

The two CIFAR banks require original Max, both fixed/calibrated ProbCover, released adaptive U, full-pool U, original NPC and Weighted NPC at each native checkpoint for a completed gate. ImageNet50 requires both U variants, Max and both ProbCover policies; the later ImageNet50 original NPC/Weighted NPC native controls enter the separate best_with_imagenet_npc coverage check as their verified scores arrive. The per-budget file retains the current partial envelope and names its winning control. Availability and the explicit matched local-minus-global ablation are in the accompanying CSVs. Fixed splits and one classifier seed limit inference to annotation-draw robustness.

## Additional ImageNet50 NPC native controls

Verified pointwise coverage includes both fresh NPC and Weighted NPC for 8/8 rate/draw scopes. The stricter envelope passes in 8 of those scopes. Individual native scores and the named winning reference are in paired.csv.

## Full native paper panel including TypiClust

Available complete scopes: 24/24. 24 pass. The full comparison also includes the fresh 300-epoch TypiClust classifier on the verified gallery and the original NPC/Weighted NPC training trajectories on every bank. Comparisons appear only where every required external classifier and the three added same-Max-label heads are present.

## Sensitivity to alternate classifiers on NPC purchases

Each NPC acquisition contributes two alternate published-style readouts: 1NN and SimpleShot trained on its AUM-retained points. This adds four controls across original and Weighted NPC. These are alternate classifiers on different purchases, rather than the original NPC trained head. The previously registered native result remains separate.

| Bank | Rate | First draw, gain (wins/4) | Second draw, gain (wins/4) |
|---|---|---:|---:|
| byol | sym20 | +2.55 (4/4) | +2.18 (4/4) |
| byol | sym30 | +2.52 (4/4) | +0.39 (2/4) |
| byol | sym40 | +0.85 (3/4) | +1.84 (4/4) |
| byol | sym50 | +0.27 (2/4) | +0.78 (4/4) |
| imagenet50 | sym20 | +2.47 (4/4) | +1.62 (3/4) |
| imagenet50 | sym30 | +2.88 (4/4) | +2.94 (4/4) |
| imagenet50 | sym40 | +2.54 (4/4) | +3.33 (4/4) |
| imagenet50 | sym50 | +3.50 (4/4) | +2.53 (4/4) |
| simclr | sym20 | +1.20 (4/4) | +1.29 (4/4) |
| simclr | sym30 | +0.03 (2/4) | +1.35 (4/4) |
| simclr | sym40 | +1.14 (4/4) | +1.57 (4/4) |
| simclr | sym50 | -0.82 (0/4) | +0.78 (4/4) |

## Conditional test-image uncertainty

Differences on symmetric 20–40%, averaged over fourteen budgets and both fresh draws. Each class-stratified resample keeps every outcome for the same test image together.

| Bank | Local minus global, pp (95% interval) | Local minus SimpleShot, pp (95% interval) |
|---|---:|---:|
| byol | +1.62 [+1.46, +1.77] | +3.86 [+3.62, +4.11] |
| imagenet50 | +3.11 [+2.72, +3.50] | +4.98 [+4.48, +5.49] |
| simclr | -0.38 [-0.52, -0.24] | +3.84 [+3.57, +4.12] |

The CSV also reports 50% separately and the combined 20–50% range. These intervals describe test-image variation conditional on the particular two draws and trained models.
