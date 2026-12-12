# Local prototypes on MaxHerding's labels under asymmetric noise

The same frozen classifier gave the strongest result on ImageNet50 BYOL. Keeping every MaxHerding image and observed label, local prototypes beat the best of seven controls at all 56 budgets and noise rates, averaging +4.11 accuracy percentage points. The matched global prototype accounted for part of the improvement. Local covariance added +2.72 points on average on ImageNet50, +0.96 on CIFAR-100 BYOL and −0.32 on CIFAR-100 SimCLR.

| Bank | Asymmetric 20% | 30% | 40% | 50% | All four rates |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 14/14, +3.30 | 14/14, +2.57 | 14/14, +2.56 | 5/14, −0.67 | **47/56, +1.94** |
| CIFAR-100 SimCLR | 13/14, +3.28 | 14/14, +2.47 | 13/14, +1.68 | 4/14, −0.53 | **44/56, +1.73** |
| ImageNet50 BYOL | 14/14, +4.88 | 14/14, +4.89 | 14/14, +3.91 | 14/14, +2.77 | **56/56, +4.11** |

Each cell is strict wins over the pointwise best of seven and mean accuracy gain in percentage points. The original classifier from each of MaxHerding, full-pool classifier U-Herding, fixed-radius ProbCover, NPC and Weighted NPC counts as one control. SimpleShot and raw cosine 1NN use exactly the candidate's MaxHerding images and observed labels. The 14 budgets are 100 to 1,400 in steps of 100 and share the same noise draw and test images.

| Four common budgets, four noise rates | vs original MaxHerding, U-Herding, ProbCover, NPC, Weighted NPC and two same-label classifiers | Above plus released U-Herding, calibrated ProbCover, TypiClust and both NPC retained-label 1NN classifiers | Above twelve plus matched global prototype |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 14/16, +2.08 | 10/16, +0.59 | 10/16, −0.13 |
| CIFAR-100 SimCLR | 12/16, +1.41 | 8/16, +0.31 | 1/16, −1.05 |
| ImageNet50 BYOL | 16/16, +4.53 | **14/16, +3.77** | **14/16, +2.70** |

All three jobs reproduced the original clean scores. Both CIFAR jobs also reproduced the official fixed human-label condition. The four classifiers matched at every one of the 70 shared checkpoints. Graph diffusion and additional classifier jobs were submitted on Phoenix. The tables above use verified local results. Their reference sets are named explicitly.

### Independent CIFAR-100 SimCLR check

On a fresh synthetic annotation draw with the same eligible training images and a reconstructed SimCLR feature bank, the local prototype beat the strongest MaxHerding, U-Herding and ProbCover MLP in **12/16 asymmetric comparisons, +1.55 pp**. Including SimpleShot, raw 1NN and graph diffusion on the identical MaxHerding labels gave **5/16, −0.78**. The corresponding symmetric comparisons were **14/16, +4.14** and **11/16, +0.39**. Across all 56 asymmetric budget–rate cells the mean local-minus-global difference was **−0.45 pp** with a class-stratified paired test-image interval of **[−0.62, −0.29]**. The interval holds the chosen images and annotation draw fixed. [Independent method, scores and controls](fresh_simclr/RESULTS.md)

[Frozen protocol](PROTOCOL.md) · [Full scorecard](summary.csv) · [Each budget and the strongest reference at that budget](paired.csv)

### Collecting the original-draw diffusion checks

The original Phoenix run directory is `/cs/labs/daphna/tomn/projects/prototype_asymmetric_20261211`. The three prototype jobs finished and their scores are in this report. The six additional jobs already have IDs in [the job ledger](jobs.csv). The shared SSH session expired before their results were retrieved. On reconnection, inspect those IDs and logs, collect each bank's `diffusion/<bank>/accuracy.csv`, `same_labels/<bank>/accuracy.csv` and `<bank>/npc_retained_simple.csv`, then run `report.py`. It verifies the original neural input memberships, kept NPC masks and clean/human replay before creating the expanded pairs. Use `vast_herding_dashboard_20261120/refresh_adaptive_dashboard.sh` to publish the refreshed scorecard. The independent CPU SimCLR diffusion study above is already complete.
