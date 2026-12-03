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

### Center placement, from the first label to the next purchase

1. Embed the 45,000 pool images with the reference BYOL features. Start with its exact 100 MaxHerding purchases. Write L for the purchased images and m for their number. A radius neighbor lies within distance 0.65 on the unit features, with one self-edge.
2. For each pool target j, count the images inside its radius neighborhood that have no purchased radius neighbor. Call that count H(j).
3. Find j's nearest purchase by Gaussian similarity and call its observed class y. Temporarily set that purchase aside. Draw m times **with replacement** from the other m−1 purchases. Let u(j) be the probability that the closest purchase in this draw has an observed class different from y. Compute this probability exactly by sorting the backups. Backup rank k=1 is the closest of those remaining. Its chance to be the nearest in the resample is `[(m−k)/(m−1)]^m − [(m−k−1)/(m−1)]^m`. Sum these probabilities over backups whose labels differ from y.
4. Set `ω(j)=H(j)[1+u(j)]`. The matched comparisons use 1, H(j), 1+u(j), and the calibrated classifier uncertainty from lab U-Herding. Freeze ω for the next batch.
5. For each available image i compute `Σ_j ω(j) max(0, K(i,j)−best(j))`, where K is the original Gaussian similarity and best(j) is its largest similarity to a selected image. Buy the highest-scoring image and update best. Repeat to buy 100, reveal their usual training annotations, and return to step 2. Train the original classifier on every purchased label. In a frozen batch, every weight is nonnegative, so the usual diminishing-returns property of weighted coverage holds.

**A three-purchase example.** For target j the nearest label is cat. The two backups in order are dog, cat. Dog appears at least once in three draws with probability 1−(1/2)³=7/8. If H(j)=2, the target weight is 2(1+7/8)=3.75. Suppose candidate A improves similarity by 0.30 for a different target of weight 1. Candidate B improves it by 0.12 for j. All other improvements are zero. Plain Max selects A (0.30 vs 0.12). H alone also selects A (0.30 vs 0.24). The center placement selects B (0.30 vs 0.45). This is an illustrative computation, separate from measured test accuracy.
