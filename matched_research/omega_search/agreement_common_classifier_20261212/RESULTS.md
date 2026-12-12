# Neighborhood agreement with the same classifier across acquisitions

Each candidate and reference acquisition used its actual image order. Each saw the same label on a shared image. A single local-covariance class prototype was used for every method in the six-acquisition comparison. All 1,428 archived reference checkpoints with that classifier reproduced exactly.

| All 14 budgets, symmetric 20–50% | vs same-head ProbCover | vs best of six with same head | vs six, native systems and available graph controls |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 43/56, +0.33 | 41/56, +0.27 | 40/56, +0.20 |
| CIFAR-100 SimCLR | 46/56, +0.58 | 26/56, −0.19 | 26/56, −0.27 |
| ImageNet50 BYOL | 51/56, +1.19 | 0/56, −5.84 | 0/56, −5.94 |

Cells give strict wins and mean test-accuracy differences in percentage points. The six methods are MaxHerding, fixed full-pool classifier U-Herding, ProbCover, released U-Herding, calibrated ProbCover and TypiClust. The native panel also includes original NPC and Weighted NPC with their own released classifiers. Correct & Smooth is a further four-budget comparison with its own denominator in the paired file.

The two independent symmetric BYOL annotation draws gave 14/16, +0.40 and 7/16, −0.10 against the six shared-head acquisitions. The same feature bank and test images were reused. The method improved the data selected by ProbCover, but the measured gains across the other selectors were small on CIFAR and negative on ImageNet50.

[Step-by-step method](PROTOCOL.md) · [Every paired score](paired.csv) · [By draw and regime](summary.csv)
