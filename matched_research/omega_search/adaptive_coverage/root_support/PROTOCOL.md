# Square root of remaining neighborhood support

The complete static density ablation gained 2.44 neural accuracy points when raw radius degree was replaced with its square root. With the original raw residual weights, the vote-discounted arm beat all three herding controls in 151/170 paired 1NN cells, and the hard uncovered-neighbor arm did so in 121/170. Both trailed plain ProbCover on all 170 1NN cells. Their full neural grids were still pending when this follow-up was specified.

Keep each residual definition, geometry, budget, feature, annotation, classifier, and comparison exactly as in the [residual support study](../support/PROTOCOL.md). Change one line after summing residual support for target j. The old weight is the sum of residuals of the images in j's radius neighborhood. The new weight is the square root of that same sum.

For the hard rule, each neighbor contributes one if it has no purchased neighbor, zero otherwise. For the vote rule, each neighbor contributes q raised to its local vote-count margin, with the same disagreement estimate q as the original arm. A target whose neighbors contribute total residual support of 16 has weight 4 in the new rule. A target with total support of 1 still has weight 1. Take the square root after the sum.

The reference for incremental attribution is each unsquared residual arm. The four arms cross residual definition with the square-root transform. Plain MaxHerding, lab U-Herding and original 1+u remain the primary benchmarks. All experiments include clean, the eight synthetic noise conditions and official human CIFAR-100N reported separately. All thresholds, primary neural classifier, secondary cosine 1NN and common greedy selector follow the parent protocol. No noise-rate input chooses the rule.
