# Gaussian boundary discount for error detection

The geometric discount reduced average error-detection AUROC across all four prespecified domains. Its largest decline occurred on symmetric noise. All scores rank mistakes of the same unmodified 1NN predictions. All 40 evaluations used 10,000 original clean test labels and the same MaxHerding histories.

| Domain | Trust-valid cells | Geometric AUROC | Raw bootstrap | 10-NN confidence | Released Trust |
|---|---:|---:|---:|---:|---:|
| Clean | 4 | .863 | .891 | .878 | .882 |
| Symmetric | 12 | .768 | .905 | .890 | .909 |
| Asymmetric | 12 | .736 | .783 | .783 | .756 |
| CIFAR-100N human | 3 | .783 | .895 | .892 | .891 |

All four scores are evaluated on the same 31 supported cells above. Nine additional cells had one or more classes with fewer than two acquired labels. The released default Trust Score requires two examples per class. Across all 40 cells the geometric AUROC delta against bootstrap averaged −.017 on clean, −.122 on symmetric, −.032 on asymmetric, and −.090 on human noise.

Mean changes in accuracy in percentage points after discarding the least confident 10% or 20% on the same 31 cells:

| Domain | vs bootstrap at 90% kept | vs Trust at 90% | vs bootstrap at 80% | vs Trust at 80% |
|---|---:|---:|---:|---:|
| Clean | −0.69 | −0.22 | −2.03 | −1.00 |
| Symmetric | −0.72 | −0.94 | −2.47 | −2.62 |
| Asymmetric | −0.58 | +0.33 | −2.16 | −0.35 |
| CIFAR-100N human | −0.84 | −0.70 | −2.98 | −2.26 |

Without rejecting any examples, 1NN accuracy over the full checkpoint grid averaged 51.45% clean, 34.98% symmetric, 35.18% asymmetric, and 38.73% human. No domain passed the criterion for a fresh replication. Every score, cutoff and paired difference (including the 10-NN control) is preserved in the raw files and summary.csv. No active acquisition method was changed by this study.
