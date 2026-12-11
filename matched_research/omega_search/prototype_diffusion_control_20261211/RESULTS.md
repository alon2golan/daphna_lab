# Same-label graph diffusion and the local prototype

This stronger frozen-feature control shares the candidate's selected images, observed labels, training graph eligibility and original clean test split. The label-propagation calculation comes from Iscen et al.; this evaluation uses an inductive test-image extension, with all encoders frozen. The original study's predeclared paper reference panel remains recorded separately. [Control definition and paper](PROTOCOL.md)

Each entry gives strict wins and mean advantage, in accuracy percentage points, across the 14 budgets from 100 to 1,400. For CIFAR and ImageNet50 these are the original annotation draws. STL-10 contributes two independent noise draws. Each cell compares against the better of the original strongest reference and the measured frozen graph diffusion classifier, at that exact budget.

| Dataset and encoder | Symmetric 20–40% | Symmetric 50% |
|---|---:|---:|
| CIFAR-100 BYOL | 34/42, +1.46 | 7/14, −0.11 |
| CIFAR-100 SimCLR | 36/42, +0.88 | 3/14, −0.63 |
| ImageNet50 BYOL | 38/42, +1.15 | 13/14, +1.67 |
| STL-10 SimCLR | 84/84, +1.71 | 27/28, +1.94 |

Directly against diffusion alone, the prototype won 47/56 (+1.49) on CIFAR-100 BYOL, 48/56 (+1.50) on SimCLR, 51/56 (+1.38) on ImageNet50 and 111/112 (+3.38) on STL-10. Against the strongest measured external reference, the STL result is 111/112 (+1.77). Clean STL lost three of its four screened budgets, averaging −1.83. Fresh core-dataset native panels are reported separately at 200, 400, 800 and 1,400 labels. [Each paired checkpoint](paired.csv) · [By noise and draw](summary.csv)

On the two fresh draws, the complete native panel plus three same-label classifiers yielded 94/96 wins (+2.14 pp). Including graph diffusion and alternate 1NN/SimpleShot classifiers on labels retained by NPC and Weighted NPC yielded 66/96 (+0.67 pp). Also requiring the prototype to beat the matched global covariance version gave 51/96 (+0.19 pp). The latter comparison reached 28/32 on ImageNet50 BYOL (+1.16 pp), 19/32 on CIFAR-100 BYOL (+0.15 pp) and 4/32 on CIFAR-100 SimCLR (−0.74 pp). [Dataset breakdown and pseudocode](../prototype_maxherding_20261211/CONCLUSIONS.md)
