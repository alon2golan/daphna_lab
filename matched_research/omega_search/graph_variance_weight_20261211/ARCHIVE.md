# Could the existing 20 coverage rules solve the cross-dataset problem?

This is a retrospective analysis of the original 100–1,400 label curves. Each comparison uses the native 300-epoch MLP, seed 0, the same annotation vector and the same budget. The six references are raw MaxHerding, full-pool classifier U-Herding, released adaptive U-Herding, fixed ProbCover, calibrated ProbCover and TypiClust. The score is the difference from the strongest reference at that budget. Every cell in the table has all six references. The twenty options are the five previously evaluated weights in each of the four original CovHerding families. These results do not measure the new graph-variance weight.

| Dataset and encoder | Noise | Wins of best fixed rule by mean | Mean gain | Wins possible choosing the best of 20 at each budget |
|---|---|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 6/14 | +0.03 pp | 8/14 |
| CIFAR-100 BYOL | Symmetric 20–50% | 19/56 | −0.22 pp | 34/56 |
| CIFAR-100 SimCLR | Clean | 10/14 | +0.39 pp | 11/14 |
| CIFAR-100 SimCLR | Symmetric 20–50% | 35/56 | +0.30 pp | 43/56 |
| ImageNet50 BYOL | Clean | 0/14 | −1.41 pp | 0/14 |
| ImageNet50 BYOL | Symmetric 20–50% | 6/56 | −1.34 pp | 11/56 |
| CIFAR-100 BYOL | Asymmetric 20–50% | 23/56 | −0.25 pp | 38/56 |
| CIFAR-100 SimCLR | Asymmetric 20–50% | 37/56 | +0.16 pp | 43/56 |
| ImageNet50 BYOL | Asymmetric 20–50% | 7/56 | −1.64 pp | 16/56 |

Both choices use the measured test results in hindsight. Even choosing the highest-scoring one of these twenty histories separately in each ImageNet50 cell yields only 11/56 wins on symmetric noise and 16/56 on asymmetric noise. A cross-dataset acquisition winner would need a different selection history there. The completed six-reference comparison covers all budgets in both noise families. The three-reference comparisons and fixed human condition are also available. [Per-regime results](archive_ceiling.csv) · [Every fixed rule](archive_fixed_methods.csv)

A second analysis chose a fixed rule using only its worst mean gain on the other two feature banks, then scored it on the bank left out. All three held-out symmetric means were negative. BYOL and SimCLR share the CIFAR-100 dataset. This is a transfer check across feature banks and datasets on existing draws. [Selection rule and held-out results](archive_bank_transfer.csv)
