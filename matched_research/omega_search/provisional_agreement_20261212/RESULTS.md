# Agreement-weighted ProbCover

Only the number of votes a newly covered target contributes changes. The unweighted first proposal defines neighborhoods and uses no annotations. The second pass is the actual selection. All six unit-weight replays reproduced every choice up to 1,400 labels.

The table uses the original 300-epoch MLP. Entries show strict budget wins and mean accuracy gain in percentage points. Core means the best of MaxHerding, classifier U-Herding and plain ProbCover at each checkpoint. Eight adds the released U-Herding selector, calibrated ProbCover, TypiClust and the original classifiers of NPC and Weighted NPC.

| Symmetric 20–50% | vs ProbCover | vs core | vs eight |
|---|---:|---:|---:|
| CIFAR-100 BYOL, original draw, 14 budgets | 45/56, +0.68 | 43/56, +0.56 | 25/56, −0.72 |
| CIFAR-100 SimCLR, original draw, 14 budgets | 39/56, +0.32 | 36/56, +0.26 | 9/56, −1.31 |
| ImageNet50 BYOL, original draw, four budgets | 14/16, +2.30 | 0/16, −5.66 | 0/16, −6.23 |
| CIFAR-100 BYOL, two independent annotation draws, four budgets each | 22/32, +0.40 | 20/32, +0.32 | 5/32, −1.33 |
| CIFAR-100 SimCLR, same two independent draws | 18/32, +0.01 | 11/32, −0.29 | 4/32, −1.58 |

Clean CIFAR BYOL beat the eight controls at 11/14 budgets (+0.34 pp), clean SimCLR at 5/14 (−0.19 pp), and clean ImageNet50 at 0/4 (−10.19 pp). The original four-budget screen used 100, 400, 800 and 1,400 labels. The two independent draws used the common available checkpoints 200, 400, 800 and 1,400. Budgets on a trajectory share labeled images. The independent noise draws use the same test images.

All 432 original MLP checkpoints and 812 raw 1NN checkpoints are complete, as are the 64 independent candidate fits. Clean, asymmetric and fixed human results are available separately in the [original table](summary.csv) and [independent draw comparisons](confirmation/paired.csv). The complete comparison supports a modest BYOL improvement over plain ProbCover. The cross-dataset acquisition criterion remains open.
