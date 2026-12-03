# How much does uncertainty add to uncovered support?

The original neural comparison is complete. Each method used the same BYOL features, training split, annotation vector, native 300-epoch classifier and clean 10,000-image CIFAR-100 test set. The herding methods shared their first 100 purchases. The table averages budgets 400 through 2,000 in steps of 100. A joint win requires higher accuracy than MaxHerding, lab fixed-bandwidth U-Herding and the original 1+u at the same budget.

**One change to MaxHerding.** Each target j receives a weight in its original Gaussian gain. H counts the radius neighbors of j that still lack a purchased representative. The *neighbor* rule sums 1+u(t) over these neighbors. The *center* rule multiplies H by 1+u(j). Here u is the probability that resampling backup purchases changes the nearest observed class. Both use every purchased annotation. [Full equations, pseudocode and worked example](PROTOCOL.md)

| Original MLP, equal weight across ten conditions | Weight H alone | Neighbor weight | Center weight |
|---|---:|---:|---:|
| Mean accuracy | 46.53% | 46.69% | 46.57% |
| Gain over MaxHerding | +1.26 | +1.42 | +1.31 |
| Gain over lab U-Herding | +0.83 | +0.99 | +0.87 |
| Gain over original 1+u | +0.88 | +1.04 | +0.93 |
| Gain over released U-Herding on BYOL | +1.64 | +1.80 | +1.68 |
| Gain over plain ProbCover | −0.35 | −0.19 | −0.30 |
| Gain over released NPC acquisitions with the shared classifier | −0.43 | −0.27 | −0.38 |
| Gain over released Weighted NPC acquisitions with the shared classifier | −0.65 | −0.49 | −0.61 |
| Joint wins | 109/170 | 112/170 | 104/170 |

Each difference is in accuracy percentage points. The released U-Herding code uses its published bandwidth and candidate subsampling. The lab U row isolates the target weight under the shared kernel. Netta’s acquisitions retain their AUM feedback, while this cross-selector comparison gives the same classifier every purchased observation. Its released filtered training pipeline has a separate end-to-end result. [U-Herding controls](../published_uherding/README.md) · [NPC controls](../published_npc/README.md)

Netta's original filtered, 500-epoch Framework 2 linear classifier averaged 46.55% for NPC and 46.64% for Weighted NPC over the same 170 budgets and settings. The neighbor-weight method with the 300-epoch MLP averaged 46.69%. Its end-to-end leads were +0.13 and +0.04 points. Changing the predictor and training subset together prevents attributing these small differences to acquisition. The matched-predictor comparisons above give the corresponding selections −0.27 and −0.49 points. [Released end-to-end measurements](../../results/published.csv)

| Neighbor weight, original MLP | vs Max | vs lab U | vs 1+u | vs H | vs ProbCover | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| Clean | +0.76 | −0.03 | +0.41 | −0.28 | −1.49 | 3/17 |
| Symmetric 20% | +0.95 | +0.31 | +0.63 | +0.63 | −0.75 | 9/17 |
| Symmetric 30% | +1.10 | +0.09 | +0.53 | +0.32 | −0.19 | 7/17 |
| Symmetric 40% | +2.83 | +1.43 | +2.23 | −0.12 | −0.35 | 13/17 |
| Symmetric 50% | +2.04 | +2.08 | +2.04 | +0.35 | +0.77 | 16/17 |
| Asymmetric 20% | +1.56 | +1.93 | +0.89 | +0.11 | −0.39 | 16/17 |
| Asymmetric 30% | +1.44 | +1.57 | +1.18 | +0.11 | −0.40 | 16/17 |
| Asymmetric 40% | +1.69 | +1.02 | +1.26 | +0.21 | +0.36 | 14/17 |
| Asymmetric 50% | +1.36 | +1.73 | +1.22 | +0.26 | −0.03 | 13/17 |
| CIFAR-100N human | +0.48 | −0.25 | +0.03 | +0.00 | +0.61 | 5/17 |

The neighbor rule passed the prespecified 0.5-point and 14/17-win thresholds against the three herding controls in four settings. The center rule passed in one, symmetric 50%. Giving uncertainty to the neighbors added only 0.16 points overall to H. Giving it to the center added 0.05. The simpler geometric weight accounts for most of the gain. [Full scorecard including absolute accuracy and both classifiers](scorecard.csv) · [Four-way ablation](factorial_summary.csv) · [Paired per-image intervals](paired_intervals.csv)

With cosine 1NN the center rule won 158/170 joint comparisons, and the neighbor rule won 143/170. Plain ProbCover beat both at every original 1NN checkpoint in this range. The center rule underwent prospective replication after the 1NN screen. Changes to the annotation draw and acquisition pool reduced its joint win count. The neighbor rule's discovery results still need an independent full-budget neural replication. [New annotation draws](../uncertain_draw_confirmation/RESULTS.md) · [New pools](../uncertain_pool_confirmation/RESULTS.md)
