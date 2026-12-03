# One full-budget noise replication passed and one failed

With the original full 45k acquisition pool, regenerate the entire H(1+u) trajectory for each new asymmetric-40 annotation draw. Seed-zero cosine 1NN gave the following differences, averaged over the 17 budgets from 400 through 2,000.

| Asymmetric-40 draw | vs MaxHerding | vs lab U-Herding | vs 1+u | Wins over all three at once |
|---|---:|---:|---:|---:|
| 20261231 | +1.35 | +1.75 | +1.59 | 17/17 |
| 20270101 | +0.17 | +0.25 | +0.02 | 5/17 |

In the separate five-budget folds on these same 45k images, adding the multiplier to H improved 1NN on all four symmetric rates in both folds. Even with those improvements, H(1+u) lost to 1+u alone at symmetric 30%, 40%, and 50% on the second fold. The improvement over H on clean was −0.24 in both folds. Clean and CIFAR-100N use fixed annotations and have identical 1NN reads when repeated with a different neural head seed. They count as one annotation condition each. All measurements use the original clean test images.

The primary native neural model is evaluated separately in the same files when its fits finish. [Matched per-reference estimates](paired_summary.csv) · [Complete 1NN grid](one_nn.csv).
