# Uncertainty among still-unrepresented neighbors

This follow-up was specified after the first four complete native comparisons. Giving a target the count of its still-uncovered neighbors was stronger than vote-discounted support on the original neural classifier. Over all 17 budgets the hard count gained +1.04 pp over MaxHerding on clean, +2.95 on symmetric 40%, and +1.48 on asymmetric 40%. On CIFAR-100N it gained +0.48 vs Max, −0.25 vs lab U-Herding and +0.03 vs 1+u. The previous direct additive-ProbCover study gained +1.32 vs ProbCover on human labels under this classifier. These original single-draw observations motivated using instability only to prioritize locations that still lack close representatives.

Use exactly the original bootstrap weight b(t)=1+u(t) for each pool target t at the start of the batch. Here u is the probability that the nearest purchased label changes class if its closest purchased example is removed and the remaining examples are resampled. Use the [same implementation](../../weights/weights.py), original ranking, sample size, tie rule and purchased noisy annotations. Let O(t) equal one if no previously purchased image is within the original 0.65 radius, zero otherwise. Let B(j) contain target j and its radius neighbors.

| Target weight in the unchanged Gaussian MaxHerding sum | Purpose |
|---|---|
| 1 | MaxHerding |
| b(j) | Original 1+u |
| H(j) = Σ_{t∈B(j)} O(t) | Uncovered-neighbor count |
| Σ_{t∈B(j)} O(t) b(t) | Primary. Each uncovered neighbor contributes its own instability weight |
| H(j) b(j) | Placement ablation. All those neighbors inherit the target center's weight |

For two uncovered neighbors with weights 1.1 and 1.8, the primary weight is 2.9. The original count is 2. If the center's own weight is 1.3, the placement control gives 2.6. All rules use the same first 100 purchases, buy 100 at a time and use every purchased label. The two new arms require the same inputs and differ only in which image supplies the bootstrap weight. No instability is counted outside still-unrepresented neighbors. When b is constant both new arms recover the original hard-count acquisition exactly up to a common scale factor.

Report the native neural and cosine 1NN readouts at every budget in all ten conditions, including official human annotations separately. The improvement claim requires the original three herding references and comparison with H to credit the extra weighting. Use the parent thresholds and report remaining weak settings. Plain ProbCover, Netta's releases and the direct ProbCover tie ablation are separately identified reference pipelines.
