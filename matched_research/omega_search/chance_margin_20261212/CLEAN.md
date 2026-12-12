# Adjusted margin on clean ImageNet50

The [candidate](PROTOCOL.md) changes only U-Herding's target weight. All methods use the original MLP. The three main controls are MaxHerding, full-pool U-Herding and historical ProbCover. The matched column also includes the re-run U-Herding parent and radius-calibrated ProbCover. The stronger panel adds released adaptive U-Herding, TypiClust, calibrated ProbCover, and both NPC variants to the original three. Maxima are recomputed at each budget.

| Images labeled on ImageNet50 BYOL | vs strongest matched | vs strongest of eight | vs normalized two-class margin |
|---|---:|---:|---:|
| Four initial budgets of 100, 400, 800 and 1,400 | 3/4, +0.65 | 2/4, −0.04 | 3/4, +0.31 |
| Ten additional budgets | 9/10, +0.62 | 7/10, +0.05 | 5/10, +0.16 |
| All 14 budgets | 12/14, +0.63 | 9/14, +0.03 | 8/14, +0.20 |

Numbers give strict wins and mean accuracy change in percentage points. The first 100 images are shared. Additional budgets use the original selections and test images. Including the exploratory test-tuned ProbCover control in the matched panel yields 12/14 and +0.61 pp.

On CIFAR-100 the candidate won 0/4 on BYOL (−2.29 pp) and 0/4 on SimCLR (−0.89 pp) versus the strongest matched control. The gain over the best of eight on ImageNet50 is also small. This is a useful single-bank result with no broad acquisition claim. The noise screens run independently.

[Matched pairs](paired.csv) · [Screen](screen.csv) · [Totals](summary.csv)
