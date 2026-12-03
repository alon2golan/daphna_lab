# What the square root contributes on fresh folds

Taking the square root of the same vote sum improved the native classifier over the direct raw-vote control in both independent 50% symmetric and asymmetric folds. Neither high-noise setting cleared the complete prespecified test against all four controls in both folds. All 80 native MLP fits and all 80 independently computed cosine 1NN evaluations finished. Native and independent 1NN membership and accuracy matched at every checkpoint. [Frozen protocol](PROTOCOL.md)

| Condition | Native gain vs raw votes, seeds 101 / 202 | Strict wins vs raw votes | Native gain vs published ProbCover | Native gain vs plain H |
|---|---:|---:|---:|---:|
| Symmetric 50% | +1.04 / +0.71 | 4/5 and 4/5 | −1.29 / +1.41 | +0.08 / +0.18 |
| Asymmetric 50% | +1.01 / +0.54 | 5/5 and 5/5 | +1.14 / −0.75 | +2.17 / −0.27 |
| Official CIFAR-100N | +1.35 / +1.15 | 5/5 and 5/5 | +1.41 / +1.50 | +0.89 / +1.02 |
| Clean | +0.19 / +0.12 | 4/5 and 3/5 | −1.56 / −1.67 | −0.53 / −0.49 |

The entries are paired percentage-point gains averaged across 400, 800, 1,200, 1,600 and 2,000 labels. Symmetric 50% missed the lab-U comparison in both folds (+0.34 and −0.22). Asymmetric 50% passed all four primary controls on the first fold. On fold two it beat MaxHerding by +0.36 with three of five wins, below both required thresholds. The secondary 1NN gains against raw votes were +0.09/−0.33 at symmetric 50% and +0.47/−0.01 at asymmetric 50%. [Per-fold results for all six comparisons](paired_summary.csv)

On the single official human annotation vector, the candidate beat true ProbCover on four of five budgets in each head. It beat H on four of five and five of five, passing the frozen human test in both heads. It also gained +1.32/+1.30 over MaxHerding. The lab-U comparison was +0.47 (3/5) and +0.77 (4/5). Both heads use the same ordered human purchases and test set. [Decisions](decisions.csv) · [Paired cells](paired_cells.csv) · [Absolute MLP and 1NN](accuracy.csv)

Averaging five budgets and three head seeds (0, 101, 202) within each of the 10,000 clean test images, square-root voting gained **1.39 pp over published ProbCover on CIFAR-100N** (class-stratified 95% interval +0.88 to +1.89). The gains were +0.93 over H (+0.57 to +1.30) and +1.26 over raw votes (+0.89 to +1.62). On clean labels the same square-root method lost 1.60 points to ProbCover (−2.02 to −1.19). The intervals condition on the realized purchases, heads and fixed labeling vectors. [All 36 paired test-image contrasts](fixed_label_intervals.csv)
