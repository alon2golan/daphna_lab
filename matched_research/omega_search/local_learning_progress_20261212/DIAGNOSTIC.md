# Decision before acquisition accuracy

Each number is the gain from adding 100 ordinary labels in the top predicted-benefit quartile minus the gain in the bottom quartile of the next disjoint evaluation batch. Units are percentage points of future 1NN accuracy. Higher values mean the score identified where additional labels helped. This is a diagnostic using withheld training annotations. It is separate from test accuracy.

| Feature bank | ProbCover clean, weight / permutation | ProbCover symmetric 20–50%, weight / permutation |
|---|---:|---:|
| CIFAR-100 BYOL | +1.67 / −2.67 | +1.42 / −2.58 |
| CIFAR-100 SimCLR | +1.00 / −0.33 | −0.17 / +1.25 |
| Same CIFAR-100 SimCLR bank, independent annotation draw | +1.00 / −0.33 | +0.75 / −0.08 |
| ImageNet50 BYOL | +0.67 / +1.00 | −1.25 / −0.17 |

ProbCover meets the preselected clean diagnostic on the two original CIFAR banks. The clean SimCLR row is identical across annotation draws because clean observations do not change. No MaxHerding regime meets the two-bank gate. Advance **only ProbCover**, unchanged, with a full independent acquisition history for the proposed odds and the spatial permutation. Include all original feature banks, the full stated noise grid, fixed human labels and the native and 1NN readouts.
