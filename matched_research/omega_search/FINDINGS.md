# Acquisition findings

All accuracy changes are percentage points on the clean CIFAR-100 test set. The primary checkpoints are 400, 800, 1,200, 1,600 and 2,000 purchased labels. All herding and standalone uncertainty arms start with the same 100 purchases. The external ProbCover and NPC references choose their own first 100 using their released code. The standard acquisition pool contains 45,000 images.

## Risk-only MaxHerding

For each target j, sort the m already purchased examples by their similarity to it. Let y₁ be the closest observed class. Temporarily omit that neighbor and draw m of the remaining examples with replacement. Define u_j as the probability that the closest example in this resample has a different observed class. The code sums known rank probabilities exactly. For the next batch use omega_j = u_j in the original MaxHerding greedy equation. MaxHerding uses omega_j = 1. The matched additive control uses omega_j = 1 + u_j. The purchased labels and evaluation classifier are the same kinds in all three arms. Only the acquisition score changes.

### Full-pool CIFAR-100N

| Purchased | MaxHerding 1NN | Additive control 1NN | Risk-only 1NN | vs Max | vs additive |
|---:|---:|---:|---:|---:|---:|
| 400 | 37.02 | 37.36 | 37.34 | +0.32 | −0.02 |
| 800 | 38.37 | 38.98 | 39.99 | +1.62 | +1.01 |
| 1,200 | 39.11 | 39.72 | 40.65 | +1.54 | +0.93 |
| 1,600 | 39.46 | 40.25 | 40.68 | +1.22 | +0.43 |
| 2,000 | 39.67 | 40.26 | 40.79 | +1.12 | +0.53 |

The mean gain is +1.164 versus MaxHerding, +0.576 versus the additive control, +1.374 versus the lab U-Herding and +1.250 versus base JS. Stratified paired bootstrap intervals over test images are [0.74, 1.59] and [0.23, 0.93] for the first two comparisons. Each bootstrap draw treats all five budgets for one test image together. The intervals condition on the selected sets and fixed human annotations. The human setting was one of eight screened domains.

Two further 40,000-image acquisition pools gave +1.054 and +1.040 points versus MaxHerding, and +0.308 and +0.220 versus the additive control. They met the prespecified confirmation criterion in both pools. They share 35,576 training images (88.94%), the fixed human annotations and the clean test set. These are replications over pool composition.

At 2,000 labels, the two risk-only runs purchased 983 of the same images. On clean labels, the same two pools gave −0.176 and −0.402 versus MaxHerding.

Risk-only purchased more mislabeled images in the human condition (40.51% vs MaxHerding's 36.80%, averaged over budgets). A post-acquisition diagnostic holds each selected set fixed and evaluates the hypothetical clean label of its nearest anchor. Under this diagnostic the risk-only set scores 0.48 points lower. The measured penalty from using each anchor's actual human label shrinks by 1.64 points. Together these account for the observed +1.16. Clean training labels enter only this retrospective explanation. Training and reported accuracy use the original stored annotations.

### Risk-only replication on small pools

Across three 5,000-image subsets, risk-only gained +1.04 versus MaxHerding in symmetric noise, winning 44/45 budget–rate comparisons. Two unseen pools with independent symmetric 20/30/40/50% annotation draws gave +0.71 and 37/40 wins in total. The offset ablation averaged +0.35 on those new draws. Pool size matters because 2,000 labels cover 40% of a 5,000-image pool and 4.4% of the original pool. See `unit_risk/RESULTS.md`.

On the original 45,000-image pool, risk-only beat MaxHerding in 31/40 comparisons (mean +0.823), the additive control in 29/40 (+0.411), fixed-bandwidth lab U-Herding in 35/40 (+0.908), and base neighbor JS in 33/40 (+0.868). The budget means below use 1NN and the original annotations.

| Annotation condition | vs MaxHerding | vs additive |
|---|---:|---:|
| Clean | −0.124 | +0.022 |
| Human | +1.164 | +0.576 |
| Symmetric 20% | +1.106 | +0.800 |
| Symmetric 30% | +1.130 | +0.676 |
| Symmetric 50% | +1.448 | +0.722 |
| Asymmetric 20% | +1.182 | +0.554 |
| Asymmetric 30% | +0.732 | +0.138 |
| Asymmetric 50% | −0.054 | −0.198 |

### Independent symmetric noise on the original full pool

Both seeds use new annotations and the same 45,000 eligible feature vectors, initial 100 acquisitions, 10,000 test images and five primary budgets. Cells give the mean 1NN gain over the five budgets, in percentage points.

| Noise | vs Max, draw 1 | vs Max, draw 2 | vs additive, draw 1 | vs additive, draw 2 |
|---|---:|---:|---:|---:|
| Symmetric 30% | +2.660 | +2.368 | +1.896 | +1.336 |
| Symmetric 40% | +2.350 | +1.542 | +1.098 | +0.626 |
| Symmetric 50% | +1.670 | +1.798 | +0.982 | +1.092 |

Across 30 paired comparisons risk-only gained +2.065 over MaxHerding and +1.172 over the additive control, winning 28/30 against each. The two losses were at 400 labels on the second 30% and 40% draws. The conditions and budgets within an annotation seed share data and should not be counted as independent experiments.

## Broadcast disagreement

Native three-step broadcast JS bought the same set of images as MaxHerding at 400 and 1,200 labels in all seven archived clean and synthetic conditions. At 400 labels its median target weight was 1.000011–1.000019 across those conditions.

As a standalone score that buys the top 100 each round, broadcast JS averaged **−5.04** versus MaxHerding and **−3.47** versus random acquisition with 1NN evaluation (0/40 wins against either). Worst-of-two broadcast margin averaged +0.48 versus broadcast JS and −0.09 versus ordinary midpoint margin. On 32 single-batch comparisons from identical MaxHerding histories, broadcast JS averaged +0.01 against MLP-margin querying and −0.27 against continuing MaxHerding. Percentile rescaling and splitting the label pool between committee members are separate follow-ups.

Splitting the acquired labels between the two broadcast rules gained +1.60 over the original standalone JS, while remaining 3.44 points below MaxHerding. Percentile-rescaled JS inside MaxHerding gained +0.36 and +0.61 over MaxHerding at symmetric 30% and 50%, and lost 0.16 on human annotations and 0.20 on clean labels.

## Normalization for a changed nearest label

Keep risk-only acquisition and divide each target's weight by the mean positive gain in similarity among candidates that would beat its current nearest purchased image. This gives each target an expected unit of normalized gain conditional on its nearest image changing. The normalization-only control uses the same denominator with a constant numerator.

The initial three 5,000-image pools gave +1.85 points over MaxHerding and +0.81 over risk-only under symmetric noise. On two fresh pools and noise draws, the candidate gained +1.16 over MaxHerding (29/40 comparisons), +0.21 over risk-only (22/40), and +1.44 over normalization alone (37/40). The additional gain over risk-only missed the prespecified 0.5-point threshold. At 400 labels it lost 0.78 to MaxHerding, and at 1,600 and 2,000 it gained 2.20 and 2.71. These last two budgets label 32–40% of this small pool. Full-pool acquisitions were submitted separately. See `takeover/REPLICATION_RESULTS.md`.
