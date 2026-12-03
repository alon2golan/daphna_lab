# One full-budget noise replication passed and one failed

With the original full 45k acquisition pool, regenerate the entire H(1+u) trajectory for each new asymmetric-40 annotation draw. Seed-zero cosine 1NN gave the following differences, averaged over the 17 budgets from 400 through 2,000.

| Asymmetric-40 draw | vs MaxHerding | vs lab U-Herding | vs 1+u | Wins over all three at once |
|---|---:|---:|---:|---:|
| 20261231 | +1.35 | +1.75 | +1.59 | 17/17 |
| 20270101 | +0.17 | +0.25 | +0.02 | 5/17 |

In the separate five-budget folds on these same 45k images, adding the multiplier to H improved 1NN on all four symmetric rates in both folds. Even with those improvements, H(1+u) lost to 1+u alone at symmetric 30%, 40%, and 50% on the second fold. The improvement over H on clean was −0.24 in both folds. Clean and CIFAR-100N use fixed annotations and have identical 1NN reads when repeated with a different neural head seed. They count as one annotation condition each. All measurements use the original clean test images.

The original native neural model also finished all 140 checkpoints. Across 17 budgets on the first new asymmetric-40 draw, H(1+u) gained +1.53, +2.15 and +2.04 points against Max, lab U and 1+u, winning against all three at 16/17 budgets. On the second draw the gains were +0.20, +0.69 and +0.57, with 7/17 joint wins. The second draw missed the prespecified margin over Max. H alone won 17/17 and 12/17 on the same comparisons.

Across these two fixed draws the neural gain from adding the uncertainty multiplier to H was −0.18 points (paired 95% test-image interval −0.39 to +0.03). The two-draw mean over Max was +0.86 (+0.51 to +1.22). These intervals preserve the repeated budgets per test image and condition on the two realized annotation draws. In the two five-budget clean folds the multiplier changed H by +0.10 and −0.08. On the fixed human annotations its changes were +0.31 and +0.46. [All 140 neural checkpoints](accuracy.csv) · [Matched per-reference estimates](paired_summary.csv) · [Paired test-image intervals](paired_intervals.csv) · [Complete 1NN grid](one_nn.csv).

All 100 additional five-budget neural comparisons with the three herding controls are paired. Averaged equally across the two head seeds and ten conditions, H(1+u) gained +0.89 points over Max, +0.37 over lab U and +0.63 over 1+u, with 54/100 joint wins. H alone gained +0.70, +0.19 and +0.44, with 49/100. The clean and human annotation vectors are fixed across heads. Synthetic annotations vary across the two folds. [Five-budget controls](../density/confirmation/accuracy.csv)

Against the authors' plain ProbCover selector using the identical neural head, H(1+u) changed by −0.45 and +0.27 points on the two independent asymmetric-40 draws, with 7/17 wins on each. H alone changed by −0.54 (7/17) and +0.72 (13/17). Neither achieved a repeatable advantage over ProbCover here. [Independent plain ProbCover study](../fresh_probcover/PROTOCOL.md)

The external ProbCover fits also finished across all 100 five-budget comparisons. Averaged over them, the center-weighted rule trailed ProbCover by 0.05 points (49/100 wins), and H trailed by 0.24 (45/100). On the fixed human labels, center weighting beat plain ProbCover by 0.83 and 0.94 points (4/5 on each head). Its human gains over lab U were −0.11 and +0.20. On clean labels ProbCover led the center-weighted rule by 0.94 and 1.27 points. All 140 native ProbCover fits matched the independent 1NN replay on the common ordered purchases. [All independent ProbCover fits](../fresh_probcover/accuracy.csv)

At the same five budgets on all three evaluation seeds, the center rule gained 0.85 points over ProbCover on human labels (paired 95% interval 0.35 to 1.35) and lost 1.13 on clean (−1.55 to −0.71). Its human gain over the direct H ablation was 0.40 (0.14 to 0.66). Each test image stays paired across budgets and heads; these intervals condition on the observed annotation vectors, acquisitions and trained heads. [Matched per-image intervals](../fresh_probcover/fixed_label_intervals.csv)
